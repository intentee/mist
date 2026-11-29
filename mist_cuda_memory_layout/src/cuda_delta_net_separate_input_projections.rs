use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::projection_input_quantization::ProjectionInputQuantization;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaDeltaNetSeparateInputProjections {
    pub projection_input_quantization: ProjectionInputQuantization,
    pub query_key_value: CudaProjectionWeights<1>,
    pub output_gate: CudaProjectionWeights<1>,
    pub beta: CudaProjectionWeights<1>,
    pub decay: CudaProjectionWeights<1>,
}
