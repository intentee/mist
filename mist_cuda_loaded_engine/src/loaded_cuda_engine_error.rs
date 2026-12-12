use thiserror::Error;

use mist_backend_qwen4_cuda::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use mist_host_memory_probe::host_memory_probe_error::HostMemoryProbeError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;
use mist_token_byte_table::token_byte_table_error::TokenByteTableError;

#[derive(Debug, Error)]
pub enum LoadedCudaEngineError {
    #[error("the Qwen4 CUDA backend cannot load the model")]
    BackendNotLoadable(#[source] Qwen4CudaBackendError),
    #[error("the serving capacity plan cannot fit within the device and host memory budgets")]
    CapacityPlanRejected(#[source] CapacityPlanError),
    #[error("the model's vocabulary size {vocabulary_size} does not fit usize")]
    VocabularySizeExceedsUsize { vocabulary_size: u32 },
    #[error("host RAM cannot be probed from /proc/meminfo")]
    HostMemoryProbeFailed(#[source] HostMemoryProbeError),
    #[error("the tokenizer does not give a token byte table for the model's logits")]
    TokenByteTableNotBuildable(#[source] TokenByteTableError),
}
