use crate::cuda_mlp_gate_and_up_weights::CudaMlpGateAndUpWeights;
use crate::cuda_projection_weights::CudaProjectionWeights;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaMlpWeightRegions {
    pub gate_and_up: CudaMlpGateAndUpWeights,
    pub down: CudaProjectionWeights<1>,
}
