use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_transformer_decoder_tensor_inventory::embedding_layout::EmbeddingLayout;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaEmbeddingRegions {
    pub layout: EmbeddingLayout,
    pub rows: CudaDeviceRegion,
}
