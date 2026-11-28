use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaLmHeadWeight {
    pub rows: CudaDeviceRegion,
    pub dtype: DenseFloatDtype,
}
