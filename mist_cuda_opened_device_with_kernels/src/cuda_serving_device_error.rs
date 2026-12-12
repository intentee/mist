use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_version::CudaVersion;
use mist_cuda_kernel_families::kernel_families_error::KernelFamiliesError;
use mist_cuda_primary_context_leak_check::cuda_device_release_check_error::CudaDeviceReleaseCheckError;
use mist_host_memory_probe::host_memory_probe_error::HostMemoryProbeError;
use mist_supported_devices::supported_devices_error::SupportedDevicesError;

#[derive(Debug, Error)]
pub enum CudaServingDeviceError {
    #[error("the device cannot be opened")]
    DeviceNotOpenable(#[source] CudaDriverError),
    #[error(transparent)]
    DeviceReleaseNotVerified(CudaDeviceReleaseCheckError<Self>),
    #[error("the properties of the device cannot be queried")]
    DevicePropertiesNotQueried(#[source] CudaDriverError),
    #[error(
        "the device holds {total_memory_bytes} bytes, less than the {memory_budget_bytes}-byte budget of its profile"
    )]
    DeviceMemoryBelowBudget {
        total_memory_bytes: u64,
        memory_budget_bytes: u64,
    },
    #[error("the memory the device reports does not fit 64 bits")]
    DeviceMemoryExceedsU64(#[source] TryFromIntError),
    #[error("the device is not supported")]
    DeviceNotSupported(#[source] SupportedDevicesError),
    #[error(
        "the driver supports CUDA {driver_cuda_version:?}, older than the CUDA {kernels_cuda_version:?} the kernels are built with"
    )]
    DriverOlderThanKernels {
        driver_cuda_version: CudaVersion,
        kernels_cuda_version: CudaVersion,
    },
    #[error("the host memory cannot hold the device profile's pinned host budget")]
    HostMemoryNotSufficient(#[source] HostMemoryProbeError),
    #[error("the kernels cannot be loaded on the device")]
    KernelsNotLoadable(#[source] KernelFamiliesError),
}
