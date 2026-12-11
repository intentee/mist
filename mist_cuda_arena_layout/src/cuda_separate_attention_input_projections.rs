use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::projection_input_quantization::ProjectionInputQuantization;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaSeparateAttentionInputProjections<TQueryWeights> {
    pub projection_input_quantization: ProjectionInputQuantization,
    pub query: TQueryWeights,
    pub key: CudaProjectionWeights<1>,
    pub value: CudaProjectionWeights<1>,
}
