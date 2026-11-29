use std::future::IntoFuture;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use axum::Json;
use axum::Router;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::response::Response;
use axum::routing::post;
use futures_util::FutureExt;
use serde_json::Value;
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use crate::fixture_engine::FixtureEngine;
use crate::mist_bench_tests_error::MistBenchTestsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FixtureEngineReply {
    RequestedTokens,
    OneTokenFewer,
    ServerError,
    ServerErrorAfterTheFirstRequest,
    TextInsteadOfJson,
    EmptyJsonObject,
}

impl FixtureEngineReply {
    /// # Errors
    ///
    /// Returns the [`MistBenchTestsError`] of a local listener that cannot be bound or whose address cannot be read.
    pub async fn spawn_engine(self) -> Result<FixtureEngine, MistBenchTestsError> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(MistBenchTestsError::ListenerNotBound)?;
        let address = listener
            .local_addr()
            .map_err(MistBenchTestsError::ListeningAddressNotRead)?;
        let served_request_count = Arc::new(AtomicUsize::new(0));
        let generate_count = Arc::clone(&served_request_count);
        let completions_count = Arc::clone(&served_request_count);
        let router = Router::new()
            .route(
                "/v1/generate",
                post(move |Json(body): Json<Value>| async move {
                    self.reply(
                        generate_count.fetch_add(1, Ordering::Relaxed),
                        body.get("max_generated_token_count")
                            .and_then(Value::as_u64),
                        |count| json!({"generated_tokens": (0..count).collect::<Vec<u64>>()}),
                    )
                }),
            )
            .route(
                "/v1/completions",
                post(move |Json(body): Json<Value>| async move {
                    self.reply(
                        completions_count.fetch_add(1, Ordering::Relaxed),
                        body.get("max_tokens").and_then(Value::as_u64),
                        |count| json!({"usage": {"completion_tokens": count}}),
                    )
                }),
            );

        let (shutdown, shutdown_received) = oneshot::channel();
        let serving = tokio::spawn(
            axum::serve(listener, router)
                .with_graceful_shutdown(shutdown_received.map(Result::unwrap_or_default))
                .into_future(),
        );

        Ok(FixtureEngine {
            address,
            served_request_count,
            shutdown,
            serving,
        })
    }

    #[must_use]
    fn reply(
        self,
        served_request_index: usize,
        requested_token_count: Option<u64>,
        body_of_count: fn(u64) -> Value,
    ) -> Response {
        match (self, requested_token_count) {
            (Self::ServerErrorAfterTheFirstRequest, Some(count)) if served_request_index == 0 => {
                (StatusCode::OK, Json(body_of_count(count))).into_response()
            }
            (Self::RequestedTokens, Some(count)) => {
                (StatusCode::OK, Json(body_of_count(count))).into_response()
            }
            (Self::OneTokenFewer, Some(count)) => {
                (StatusCode::OK, Json(body_of_count(count.saturating_sub(1)))).into_response()
            }
            (Self::TextInsteadOfJson, Some(_)) => {
                (StatusCode::OK, "the fixture engine answers with text").into_response()
            }
            (Self::EmptyJsonObject, Some(_)) => (StatusCode::OK, Json(json!({}))).into_response(),
            (Self::ServerError | Self::ServerErrorAfterTheFirstRequest, _) | (_, None) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": "the fixture engine answers with an error"})),
            )
                .into_response(),
        }
    }
}
