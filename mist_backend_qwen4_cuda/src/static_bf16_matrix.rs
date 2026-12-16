use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::dfloat11_device_matrix::Dfloat11DeviceMatrix;

#[derive(Clone, Copy, Debug)]
pub enum StaticBf16Matrix {
    Uncompressed(CudaDeviceRegion),
    Dfloat11(Dfloat11DeviceMatrix),
}
