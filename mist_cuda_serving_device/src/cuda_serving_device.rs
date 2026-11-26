use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_properties::CudaDeviceProperties;
use mist_cuda_driver_api::cuda_version::CudaVersion;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_device_profile::device_profile::DeviceProfile;
use mist_supported_devices::supported_devices::SupportedDevices;

use crate::cuda_serving_device_error::CudaServingDeviceError;

const KERNELS_CUDA_VERSION: CudaVersion = CudaVersion {
    major: 13,
    minor: 2,
};

#[derive(Debug)]
pub struct CudaServingDevice<'devices> {
    pub kernels: CudaKernels,
    pub device_profile: &'devices dyn DeviceProfile,
}

impl<'devices> CudaServingDevice<'devices> {
    /// # Errors
    ///
    /// Returns the [`CudaServingDeviceError`] of a device that cannot be opened or queried or is not the only visible one, that is not supported, whose driver is older than the kernels, or that cannot load them.
    pub fn open(
        supported_devices: &'devices SupportedDevices,
    ) -> Result<Self, CudaServingDeviceError> {
        CudaDevice::open_only_visible()
            .map_err(CudaServingDeviceError::DeviceNotOpenable)
            .and_then(|device| {
                device
                    .properties()
                    .map_err(CudaServingDeviceError::DevicePropertiesNotQueried)
                    .and_then(
                        |CudaDeviceProperties {
                             name,
                             driver_cuda_version,
                             ..
                         }| {
                            supported_devices
                                .profile(&name)
                                .map_err(CudaServingDeviceError::DeviceNotSupported)
                                .and_then(|device_profile| {
                                    (driver_cuda_version >= KERNELS_CUDA_VERSION)
                                        .then_some(device_profile)
                                        .ok_or(CudaServingDeviceError::DriverOlderThanKernels {
                                            driver_cuda_version,
                                            kernels_cuda_version: KERNELS_CUDA_VERSION,
                                        })
                                })
                        },
                    )
                    .and_then(|device_profile| {
                        CudaKernels::load(device)
                            .map_err(CudaServingDeviceError::KernelsNotLoadable)
                            .map(|kernels| Self {
                                kernels,
                                device_profile,
                            })
                    })
            })
    }
}
