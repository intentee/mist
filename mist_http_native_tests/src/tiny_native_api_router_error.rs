use thiserror::Error;

use mist_engine_thread_tests::tiny_engine_thread_error::TinyEngineThreadError;
use mist_generation_over_engine_client_fixtures::tiny_generation_gateway_error::TinyGenerationGatewayError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;

#[derive(Debug, Error)]
pub enum TinyNativeApiRouterError {
    #[error("the tiny capacity plan cannot be serialized")]
    CapacityPlanNotSerializable(#[source] CapacityPlanError),
    #[error("the tiny engine thread cannot be started")]
    EngineThreadNotStarted(#[source] TinyEngineThreadError),
    #[error("the tiny generation gateway cannot be created")]
    GenerationGatewayNotCreatable(#[source] TinyGenerationGatewayError),
}
