use crate::cuda_projection_weights::CudaProjectionWeights;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaDeltaNetSeparateInputProjections {
    pub query_key_value: CudaProjectionWeights<3>,
    pub output_gate: CudaProjectionWeights<1>,
    pub beta: CudaProjectionWeights<1>,
    pub decay: CudaProjectionWeights<1>,
}
