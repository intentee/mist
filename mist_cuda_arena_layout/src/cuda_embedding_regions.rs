use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_transformer_decoder_tensor_inventory::embedding_layout::EmbeddingLayout;
use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaEmbeddingRegions {
    pub layout: EmbeddingLayout,
    pub rows: CudaDeviceRegion,
}

impl MapTensorNames for CudaEmbeddingRegions {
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
