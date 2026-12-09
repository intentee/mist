use thiserror::Error;

use mist_generation_over_engine_client_fixtures::tiny_generation_gateway_error::TinyGenerationGatewayError;
use mist_http_openai_tests::tiny_openai_api_router_error::TinyOpenAiApiRouterError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;

#[derive(Debug, Error)]
pub enum TinyMistServerError {
    #[error("the tiny capacity plan cannot be serialized")]
    CapacityPlanNotSerializable(#[source] CapacityPlanError),
    #[error("the tiny generation gateway cannot be created")]
    GenerationGatewayNotCreatable(#[source] TinyGenerationGatewayError),
    #[error("the tiny OpenAI-compatible API cannot be created")]
    OpenAiApiNotCreatable(#[source] TinyOpenAiApiRouterError),
}
