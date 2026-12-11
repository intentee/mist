use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_transformer_decoder_tensor_inventory::rms_norm_layout::RmsNormLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaRmsNormRegions {
    pub layout: RmsNormLayout,
    pub scale: CudaDeviceRegion,
}
