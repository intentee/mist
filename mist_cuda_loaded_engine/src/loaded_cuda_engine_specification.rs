use mist_backend_qwen4_cuda::qwen4_backend_capacity::Qwen4BackendCapacity;
use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_serving_capacity_plan::startup_execution_plan::StartupExecutionPlan;

#[derive(Clone, Copy, Debug)]
pub struct LoadedCudaEngineSpecification {
    pub served_model_id: &'static str,
    pub max_context_tokens: u64,
    pub dimensions: Qwen4ModelDimensions,
    pub precision: Qwen4CheckpointPrecision,
    pub capacity: Qwen4BackendCapacity,
    pub startup_execution_plan: Option<StartupExecutionPlan>,
}
