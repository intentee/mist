use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;
use mist_transformer_decoder_tensor_inventory::swiglu_mlp_layout::SwigluMlpLayout;

use crate::cuda_mlp_weight_regions::CudaMlpWeightRegions;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaSwigluMlpRegions {
    pub layout: SwigluMlpLayout,
    pub weights: CudaMlpWeightRegions,
}

impl MapTensorNames for CudaSwigluMlpRegions {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .layout
                .with_mapped_tensor_names(map)
                .map(|layout| Self { layout, ..value })
        })
    }
}
