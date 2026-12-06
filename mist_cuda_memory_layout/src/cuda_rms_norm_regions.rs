use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_decoder_layout::map_tensor_names::MapTensorNames;
use mist_decoder_layout::rms_norm_layout::RmsNormLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaRmsNormRegions {
    pub layout: RmsNormLayout,
    pub scale: CudaDeviceRegion,
}

impl MapTensorNames for CudaRmsNormRegions {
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
