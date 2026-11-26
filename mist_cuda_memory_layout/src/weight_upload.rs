use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::weight_upload_source::WeightUploadSource;

#[derive(Clone, Debug, PartialEq)]
pub struct WeightUpload {
    pub region: CudaDeviceRegion,
    pub source: WeightUploadSource,
}
