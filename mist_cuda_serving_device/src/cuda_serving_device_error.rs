use thiserror::Error;

use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_version::CudaVersion;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_supported_devices::supported_devices_error::SupportedDevicesError;

#[derive(Debug, Error)]
pub enum CudaServingDeviceError {
    #[error("the device cannot be opened")]
    DeviceNotOpenable(#[source] CudaDriverError),
    #[error("the properties of the device cannot be queried")]
    DevicePropertiesNotQueried(#[source] CudaDriverError),
    #[error("the device is not supported")]
    DeviceNotSupported(#[source] SupportedDevicesError),
    #[error(
        "the driver supports CUDA {driver_cuda_version:?}, older than the CUDA {kernels_cuda_version:?} the kernels are built with"
    )]
    DriverOlderThanKernels {
        driver_cuda_version: CudaVersion,
        kernels_cuda_version: CudaVersion,
    },
    #[error("the kernels cannot be loaded on the device")]
    KernelsNotLoadable(#[source] CudaKernelsError),
}
