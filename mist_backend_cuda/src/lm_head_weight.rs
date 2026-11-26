use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_dtype::safetensors_dtype::SafetensorsDtype;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LmHeadWeight {
    pub rows: CudaDeviceRegion,
    pub dtype: SafetensorsDtype,
}
