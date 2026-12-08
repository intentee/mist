use mist_backend_cuda::cuda_round_launches::CudaRoundLaunches;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;

#[derive(Clone)]
pub struct PurposeRoundLaunches {
    pub forward_pass_purpose: CudaForwardPassPurpose,
    pub round_launches: CudaRoundLaunches,
}
