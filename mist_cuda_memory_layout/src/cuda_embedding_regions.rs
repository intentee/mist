use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_decoder_layout::embedding_layout::EmbeddingLayout;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaEmbeddingRegions {
    pub layout: EmbeddingLayout,
    pub rows: CudaDeviceRegion,
}
