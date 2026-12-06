use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_backend_cuda::cuda_round_launches::CudaRoundLaunches;

#[derive(Clone)]
pub struct PurposeRoundLaunches {
    pub forward_pass_purpose: CudaForwardPassPurpose,
    pub round_launches: CudaRoundLaunches,
}
