use mist_transformer_decoder_tensor_inventory::swiglu_mlp_layout::SwigluMlpLayout;

use crate::cuda_mlp_weight_regions::CudaMlpWeightRegions;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaSwigluMlpRegions {
    pub layout: SwigluMlpLayout,
    pub weights: CudaMlpWeightRegions,
}
