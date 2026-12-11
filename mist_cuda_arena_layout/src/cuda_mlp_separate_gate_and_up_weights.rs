use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::projection_input_quantization::ProjectionInputQuantization;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaMlpSeparateGateAndUpWeights {
    pub projection_input_quantization: ProjectionInputQuantization,
    pub gate: CudaProjectionWeights<1>,
    pub up: CudaProjectionWeights<1>,
}
