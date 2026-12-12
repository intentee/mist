use std::future::Future;
use std::future::IntoFuture;
use std::io;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use futures_util::TryFutureExt;
use futures_util::future;
use tokio::net::TcpListener;
use tokio::task;

use mist_backend::backend::Backend;
use mist_engine_thread::engine_thread::EngineThread;
use mist_http_native::native_status_api::NativeStatusApi;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::mist_server_error::MistServerError;

const BYTES_PER_SERVED_CONTEXT_TOKEN_BODY_BUDGET: u64 = 128;
const MINIMUM_HTTP_BODY_LIMIT_BYTES: usize = 2 * 1024 * 1024;

pub struct MistServer<
    TBackend: Backend<Error: Send + Sync + 'static> + Send + Sync + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
> {
    pub engine_thread: EngineThread<TBackend, TTokenConstraint>,
    pub capacity_plan: CapacityPlan,
    pub model_api_router: Router,
}

impl<TBackend, TTokenConstraint> MistServer<TBackend, TTokenConstraint>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + Sync + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
{
    /// # Errors
    ///
    /// Returns the [`MistServerError`] of a capacity plan that cannot be serialized for the status API, of an announcement that the server serves which cannot be written, of an engine thread that ended with a failure or whose shutdown task cannot be joined, of a serving failure together with such an engine thread failure, or of an HTTP server that fails while serving, which axum documents it never does.
    pub async fn serve(
        self,
        listener: TcpListener,
        announce_serving: impl FnOnce() -> io::Result<()>,
        shutdown_signal: impl Future<Output = ()> + Send + 'static,
    ) -> Result<TBackend, MistServerError<TBackend, TTokenConstraint::Error>> {
        let Self {
            engine_thread,
            capacity_plan,
            model_api_router,
        } = self;
        let status_api_engine_client = engine_thread.client();
        let serving_outcome = future::ready(
            capacity_plan
                .json()
                .map_err(MistServerError::CapacityPlanNotSerializable),
        )
        .and_then(|capacity_plan_json| {
            future::ready(
                announce_serving()
                    .map_err(MistServerError::ServingNotAnnounced)
                    .map(|()| capacity_plan_json),
            )
        })
        .and_then(|capacity_plan_json| {
            let max_request_body_bytes = usize::try_from(
                capacity_plan
                    .served_context_tokens
                    .saturating_mul(BYTES_PER_SERVED_CONTEXT_TOKEN_BODY_BUDGET),
            )
            .unwrap_or(usize::MAX)
            .max(MINIMUM_HTTP_BODY_LIMIT_BYTES);

            axum::serve(
                listener,
                NativeStatusApi {
                    engine_client: status_api_engine_client,
                    capacity_plan_json,
                }
                .into_router()
                .merge(model_api_router)
                .layer(DefaultBodyLimit::max(max_request_body_bytes)),
            )
            .with_graceful_shutdown(shutdown_signal)
            .into_future()
            .map_err(MistServerError::HttpServingFailed)
        })
        .await;
        let engine_thread_outcome = task::spawn_blocking(move || engine_thread.shutdown())
            .await
            .map_err(MistServerError::EngineThreadShutdownTaskNotJoined)
            .and_then(|joined_engine_thread_outcome| {
                joined_engine_thread_outcome.map_err(MistServerError::EngineThreadEndedWithFailure)
            });

        match serving_outcome {
            Ok(()) => engine_thread_outcome,
            Err(serving_failure) => Err(match engine_thread_outcome {
                Ok(_backend_of_a_server_that_failed) => serving_failure,
                Err(engine_thread_failure) => MistServerError::ServingAndEngineThreadFailed {
                    serving_failure: Box::new(serving_failure),
                    engine_thread_failure: Box::new(engine_thread_failure),
                },
            }),
        }
    }
}
