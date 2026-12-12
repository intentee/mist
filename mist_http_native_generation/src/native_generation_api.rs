use std::iter;
use std::sync::Arc;

use axum::Json;
use axum::Router;
use axum::extract::FromRequest;
use axum::extract::Request;
use axum::extract::State;
use axum::routing::post;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::constants::MAX_ENGINE_TOP_LOG_PROBABILITY_COUNT;
use mist_continuous_batching_engine::generation_ending::GenerationEnding;
use mist_generation_over_engine_client::completed_generation::CompletedGeneration;
use mist_generation_over_engine_client::generation_gateway::GenerationGateway;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;

use crate::native_generation_api_error::NativeGenerationApiError;
use crate::native_generation_request::NativeGenerationRequest;
use crate::native_generation_response::NativeGenerationResponse;
use crate::native_log_probabilities::NativeLogProbabilities;

type GenerationApiError<TBackend, TCompiler> = NativeGenerationApiError<
    TBackend,
    <TCompiler as TokenConstraintCompiler>::Error,
    <<TCompiler as TokenConstraintCompiler>::TokenConstraint as TokenConstraint>::Error,
>;

pub struct NativeGenerationApi<
    TBackend: Backend<Error: 'static>,
    TCompiler: TokenConstraintCompiler,
> {
    pub generation_gateway: Arc<GenerationGateway<TBackend, TCompiler>>,
}

impl<TBackend, TCompiler> NativeGenerationApi<TBackend, TCompiler>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + 'static,
    TCompiler: TokenConstraintCompiler<
            TokenConstraint: Send + Sync + 'static,
            Error: Send + Sync + 'static,
        > + Send
        + Sync
        + 'static,
    <TCompiler::TokenConstraint as TokenConstraint>::Error: Send + Sync + 'static,
{
    pub fn into_router(self) -> Router {
        Router::new()
            .route("/v1/generate", post(Self::generate))
            .with_state(Arc::new(self))
    }

    async fn generate(
        State(native_generation_api): State<Arc<Self>>,
        request: Request,
    ) -> Result<Json<NativeGenerationResponse>, GenerationApiError<TBackend, TCompiler>> {
        let Json(native_generation_request) =
            Json::<NativeGenerationRequest>::from_request(request, &())
                .await
                .map_err(NativeGenerationApiError::RequestBodyRejected)?;

        if let NativeLogProbabilities::Included { top_count } =
            native_generation_request.log_probabilities
            && top_count > MAX_ENGINE_TOP_LOG_PROBABILITY_COUNT
        {
            return Err(
                NativeGenerationApiError::TopLogProbabilityCountExceedsMaximum {
                    requested: top_count,
                    maximum: MAX_ENGINE_TOP_LOG_PROBABILITY_COUNT,
                },
            );
        }

        native_generation_api
            .generation_gateway
            .generate(native_generation_request.into())
            .await
            .map(
                |CompletedGeneration {
                     generation_id,
                     output_tokens,
                     ending,
                     ..
                 }| {
                    let finish_reason = ending.finish_reason();

                    Json(NativeGenerationResponse {
                        generation_id: generation_id.arrival_index,
                        generated_tokens: match ending {
                            GenerationEnding::MaxGeneratedTokenCountReached => output_tokens,
                            GenerationEnding::StopTokenGenerated { stop_token } => output_tokens
                                .into_iter()
                                .chain(iter::once(stop_token))
                                .collect(),
                        },
                        finish_reason,
                    })
                },
            )
            .map_err(NativeGenerationApiError::GenerationFailed)
    }
}
