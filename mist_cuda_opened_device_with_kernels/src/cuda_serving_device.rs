use mist_cuda_cubin_kernel_launcher::constants::CUBIN_CUDA_MAJOR_VERSION;
use mist_cuda_cubin_kernel_launcher::constants::CUBIN_CUDA_MINOR_VERSION;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_properties::CudaDeviceProperties;
use mist_cuda_driver_api::cuda_version::CudaVersion;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_primary_context_leak_check::device_release_verified_after_failure::device_release_verified_after_failure;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile::hardware_capabilities::HardwareCapabilities;
use mist_host_memory_probe::host_memory_info::HostMemoryInfo;
use mist_supported_devices::supported_devices::SupportedDevices;

use crate::cuda_serving_device_error::CudaServingDeviceError;

#[derive(Debug)]
pub struct CudaServingDevice<'devices> {
    pub kernels: KernelFamilies,
    pub device_profile: &'devices dyn DeviceProfile,
    pub hardware_capabilities: HardwareCapabilities,
}

impl<'devices> CudaServingDevice<'devices> {
    /// # Errors
    ///
    /// Returns the [`CudaServingDeviceError`] of a device that cannot be opened or queried or is not the only visible one, that is not supported, whose driver is older than the kernels, that holds less memory than its profile's budget, or that cannot load the kernels, together with its release when that cannot be verified afterwards.
    pub fn open(
        supported_devices: &'devices SupportedDevices,
    ) -> Result<Self, CudaServingDeviceError> {
        CudaDevice::open_only_visible()
            .map_err(CudaServingDeviceError::DeviceNotOpenable)
            .and_then(|device| {
                device_release_verified_after_failure(
                    || Self::of_opened_device(device, supported_devices),
                    CudaServingDeviceError::DeviceReleaseNotVerified,
                )
            })
    }

    fn of_opened_device(
        device: CudaDevice,
        supported_devices: &'devices SupportedDevices,
    ) -> Result<Self, CudaServingDeviceError> {
        device
            .properties()
            .map_err(CudaServingDeviceError::DevicePropertiesNotQueried)
            .and_then(|properties| {
                let CudaDeviceProperties {
                    name,
                    total_memory_bytes,
                    driver_cuda_version,
                    multiprocessor_count,
                    memory_bandwidth_bytes_per_second,
                    l2_cache_bytes,
                    ..
                } = properties;

                supported_devices
                    .device_profile(&name)
                    .map_err(CudaServingDeviceError::DeviceNotSupported)
                    .and_then(|device_profile| {
                        let kernels_cuda_version = CudaVersion {
                            major: i32::from(CUBIN_CUDA_MAJOR_VERSION),
                            minor: i32::from(CUBIN_CUDA_MINOR_VERSION),
                        };

                        (driver_cuda_version >= kernels_cuda_version)
                            .then_some(device_profile)
                            .ok_or(CudaServingDeviceError::DriverOlderThanKernels {
                                driver_cuda_version,
                                kernels_cuda_version,
                            })
                    })
                    .and_then(|device_profile| {
                        let memory_budget_bytes = device_profile.memory_budget_bytes();

                        u64::try_from(total_memory_bytes)
                            .map_err(CudaServingDeviceError::DeviceMemoryExceedsU64)
                            .and_then(|total_memory_bytes| {
                                (total_memory_bytes >= memory_budget_bytes)
                                    .then_some(device_profile)
                                    .ok_or(CudaServingDeviceError::DeviceMemoryBelowBudget {
                                        total_memory_bytes,
                                        memory_budget_bytes,
                                    })
                            })
                    })
                    .and_then(|device_profile| {
                        let host_pinned_memory_budget_bytes =
                            device_profile.host_pinned_memory_budget_bytes();
                        HostMemoryInfo::read_proc_meminfo()
                            .and_then(|host_memory| {
                                host_memory
                                    .ensure_available(host_pinned_memory_budget_bytes)
                                    .map(|()| host_memory)
                            })
                            .map_err(CudaServingDeviceError::HostMemoryNotSufficient)
                            .map(
                                |HostMemoryInfo {
                                     total_bytes,
                                     available_bytes,
                                 }| {
                                    (
                                        device_profile,
                                        HardwareCapabilities {
                                            device_memory_budget_bytes: device_profile
                                                .memory_budget_bytes(),
                                            host_pinned_memory_budget_bytes:
                                                host_pinned_memory_budget_bytes.min(total_bytes),
                                            host_total_memory_bytes: total_bytes,
                                            host_available_memory_bytes: available_bytes,
                                            device_multiprocessor_count: multiprocessor_count,
                                            device_memory_bandwidth_bytes_per_second:
                                                memory_bandwidth_bytes_per_second,
                                            device_l2_cache_bytes: l2_cache_bytes,
                                        },
                                    )
                                },
                            )
                    })
            })
            .and_then(|(device_profile, hardware_capabilities)| {
                KernelFamilies::load(device)
                    .map_err(CudaServingDeviceError::KernelsNotLoadable)
                    .map(|kernels| Self {
                        kernels,
                        device_profile,
                        hardware_capabilities,
                    })
            })
    }
}
