use crate::cuda_projection_weights::CudaProjectionWeights;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaMlpWeightRegions {
    pub gate: CudaProjectionWeights<1>,
    pub up: CudaProjectionWeights<1>,
    pub down: CudaProjectionWeights<1>,
}
