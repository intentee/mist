use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;

use crate::weight_upload_source::WeightUploadSource;

#[derive(Clone, Debug, PartialEq)]
pub struct WeightUpload {
    pub region: CudaDeviceRegion,
    pub source: WeightUploadSource,
}

impl MapTensorNames for WeightUpload {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        self.source
            .with_mapped_tensor_names(map)
            .map(|source| Self { source, ..self })
    }
}
