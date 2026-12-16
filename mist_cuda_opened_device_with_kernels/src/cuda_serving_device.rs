use mist_cuda_cubin_kernel_launcher::constants::CUBIN_CUDA_MAJOR_VERSION;
use mist_cuda_cubin_kernel_launcher::constants::CUBIN_CUDA_MINOR_VERSION;
use mist_cuda_driver_api::cuda_compute_capability::CudaComputeCapability;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_properties::CudaDeviceProperties;
use mist_cuda_driver_api::cuda_version::CudaVersion;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_primary_context_leak_check::device_release_verified_after_failure::device_release_verified_after_failure;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile::device_profile_origin::DeviceProfileOrigin;
use mist_device_profile::hardware_capabilities::HardwareCapabilities;
use mist_device_profile::resolved_device_profile::ResolvedDeviceProfile;
use mist_host_memory_probe::host_memory_info::HostMemoryInfo;
use mist_host_memory_probe::host_memory_probe_error::HostMemoryProbeError;
use mist_supported_devices::probed_cuda_device::ProbedCudaDevice;
use mist_supported_devices::supported_devices::SupportedDevices;

use crate::cuda_serving_device_error::CudaServingDeviceError;

fn resolve_device_hardware(
    CudaDeviceProperties {
        name,
        compute_capability: CudaComputeCapability { major, minor },
        total_memory_bytes,
        driver_cuda_version,
        multiprocessor_count,
        memory_bandwidth_bytes_per_second,
        l2_cache_bytes,
    }: CudaDeviceProperties,
    supported_devices: &SupportedDevices,
    read_host_memory: impl FnOnce() -> Result<HostMemoryInfo, HostMemoryProbeError>,
) -> Result<ResolvedDeviceHardware, CudaServingDeviceError> {
    u64::try_from(total_memory_bytes)
        .map_err(CudaServingDeviceError::DeviceMemoryExceedsU64)
        .and_then(|total_memory_bytes| {
            let validated_device = supported_devices
                .validate_device(ProbedCudaDevice {
                    device_name: &name,
                    compute_capability_major: major,
                    compute_capability_minor: minor,
                    total_device_memory_bytes: total_memory_bytes,
                })
                .map_err(CudaServingDeviceError::DeviceNotSupported)?;

            let kernels_cuda_version = CudaVersion {
                major: i32::from(CUBIN_CUDA_MAJOR_VERSION),
                minor: i32::from(CUBIN_CUDA_MINOR_VERSION),
            };
            if driver_cuda_version < kernels_cuda_version {
                return Err(CudaServingDeviceError::DriverOlderThanKernels {
                    driver_cuda_version,
                    kernels_cuda_version,
                });
            }

            let memory_budget_bytes = validated_device.device_memory_budget_bytes();
            if total_memory_bytes < memory_budget_bytes {
                return Err(CudaServingDeviceError::DeviceMemoryBelowBudget {
                    total_memory_bytes,
                    memory_budget_bytes,
                });
            }

            let host_memory =
                read_host_memory().map_err(CudaServingDeviceError::HostMemoryNotSufficient)?;
            let device_profile = validated_device
                .resolve_profile(host_memory.total_bytes, host_memory.available_bytes);
            let host_pinned_memory_budget_bytes = device_profile.host_pinned_memory_budget_bytes();

            if device_profile.origin == DeviceProfileOrigin::VerifiedStaticProfile {
                host_memory
                    .ensure_available(host_pinned_memory_budget_bytes)
                    .map_err(CudaServingDeviceError::HostMemoryNotSufficient)?;
            }

            let hardware_capabilities = HardwareCapabilities {
                device_memory_budget_bytes: device_profile.memory_budget_bytes(),
                host_pinned_memory_budget_bytes,
                host_total_memory_bytes: host_memory.total_bytes,
                host_available_memory_bytes: host_memory.available_bytes,
                device_multiprocessor_count: multiprocessor_count,
                device_memory_bandwidth_bytes_per_second: memory_bandwidth_bytes_per_second,
                device_l2_cache_bytes: l2_cache_bytes,
            };

            Ok(ResolvedDeviceHardware {
                device_profile,
                hardware_capabilities,
            })
        })
}

struct ResolvedDeviceHardware {
    device_profile: ResolvedDeviceProfile,
    hardware_capabilities: HardwareCapabilities,
}

#[derive(Debug)]
pub struct CudaServingDevice {
    pub kernels: KernelFamilies,
    pub device_profile: ResolvedDeviceProfile,
    pub hardware_capabilities: HardwareCapabilities,
}

impl CudaServingDevice {
    /// # Errors
    ///
    /// Returns the [`CudaServingDeviceError`] of a device that cannot be opened or queried or is not the only visible one, that is not supported, whose driver is older than the kernels, that holds less memory than its profile's budget, or that cannot load the kernels, together with its release when that cannot be verified afterwards.
    pub fn open(supported_devices: &SupportedDevices) -> Result<Self, CudaServingDeviceError> {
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
        supported_devices: &SupportedDevices,
    ) -> Result<Self, CudaServingDeviceError> {
        device
            .properties()
            .map_err(CudaServingDeviceError::DevicePropertiesNotQueried)
            .and_then(|properties| {
                resolve_device_hardware(
                    properties,
                    supported_devices,
                    HostMemoryInfo::read_proc_meminfo,
                )
            })
            .and_then(
                |ResolvedDeviceHardware {
                     device_profile,
                     hardware_capabilities,
                 }| {
                    KernelFamilies::load(device)
                        .map_err(CudaServingDeviceError::KernelsNotLoadable)
                        .map(|kernels| Self {
                            kernels,
                            device_profile,
                            hardware_capabilities,
                        })
                },
            )
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::num::NonZeroU32;
    use std::num::NonZeroU64;

    use mist_cuda_cubin_kernel_launcher::constants::CUBIN_CUDA_MAJOR_VERSION;
    use mist_cuda_cubin_kernel_launcher::constants::CUBIN_CUDA_MINOR_VERSION;
    use mist_cuda_driver_api::cuda_compute_capability::CudaComputeCapability;
    use mist_cuda_driver_api::cuda_device_properties::CudaDeviceProperties;
    use mist_cuda_driver_api::cuda_version::CudaVersion;
    use mist_device_profile::device_profile::DeviceProfile;
    use mist_device_profile::device_profile_origin::DeviceProfileOrigin;
    use mist_host_memory_probe::host_memory_info::HostMemoryInfo;
    use mist_host_memory_probe::host_memory_probe_error::HostMemoryProbeError;
    use mist_supported_devices::supported_devices::SupportedDevices;

    use super::ResolvedDeviceHardware;
    use super::resolve_device_hardware;
    use crate::cuda_serving_device_error::CudaServingDeviceError;

    fn sample_properties(
        name: &str,
        major: i32,
        minor: i32,
        total_memory_bytes: usize,
        driver_cuda_version: CudaVersion,
    ) -> CudaDeviceProperties {
        CudaDeviceProperties {
            name: name.to_owned(),
            compute_capability: CudaComputeCapability { major, minor },
            total_memory_bytes,
            driver_cuda_version,
            multiprocessor_count: NonZeroU32::MIN.saturating_add(169),
            memory_bandwidth_bytes_per_second: NonZeroU64::MIN.saturating_add(1_792_000_000_000),
            l2_cache_bytes: 96 * 1024 * 1024,
        }
    }

    #[test]
    fn validates_gpu_and_driver_before_probing_host_memory() {
        let supported = SupportedDevices::default();
        let current_driver = CudaVersion {
            major: i32::from(CUBIN_CUDA_MAJOR_VERSION),
            minor: i32::from(CUBIN_CUDA_MINOR_VERSION),
        };
        let host_probe_calls = Cell::new(0_u32);
        let probe_host = || {
            host_probe_calls.set(host_probe_calls.get().saturating_add(1));
            Ok(HostMemoryInfo {
                total_bytes: 32_000_000_000,
                available_bytes: 28_000_000_000,
            })
        };

        assert!(matches!(
            resolve_device_hardware(
                sample_properties(
                    "NVIDIA GeForce RTX 4090",
                    8,
                    9,
                    25_000_000_000,
                    current_driver
                ),
                &supported,
                probe_host,
            ),
            Err(CudaServingDeviceError::DeviceNotSupported(_))
        ));
        assert_eq!(host_probe_calls.get(), 0);

        assert!(matches!(
            resolve_device_hardware(
                sample_properties(
                    "NVIDIA GeForce RTX 5090",
                    12,
                    0,
                    33_730_658_304,
                    CudaVersion {
                        major: 12,
                        minor: 0
                    },
                ),
                &supported,
                probe_host,
            ),
            Err(CudaServingDeviceError::DriverOlderThanKernels { .. })
        ));
        assert_eq!(host_probe_calls.get(), 0);

        assert!(matches!(
            resolve_device_hardware(
                sample_properties(
                    "NVIDIA GeForce RTX 5090",
                    12,
                    0,
                    16_000_000_000,
                    current_driver
                ),
                &supported,
                probe_host,
            ),
            Err(CudaServingDeviceError::DeviceMemoryBelowBudget { .. })
        ));
        assert_eq!(host_probe_calls.get(), 0);
    }

    #[test]
    fn resolves_verified_profile_and_enforces_host_memory() {
        let supported = SupportedDevices::default();
        let current_driver = CudaVersion {
            major: i32::from(CUBIN_CUDA_MAJOR_VERSION),
            minor: i32::from(CUBIN_CUDA_MINOR_VERSION),
        };

        assert!(matches!(
            resolve_device_hardware(
                sample_properties(
                    "NVIDIA GeForce RTX 5090",
                    12,
                    0,
                    33_730_658_304,
                    current_driver
                ),
                &supported,
                || Err(HostMemoryProbeError::MissingField {
                    field: "MemAvailable"
                }),
            ),
            Err(CudaServingDeviceError::HostMemoryNotSufficient(_))
        ));

        assert!(matches!(
            resolve_device_hardware(
                sample_properties(
                    "NVIDIA GeForce RTX 5090",
                    12,
                    0,
                    33_730_658_304,
                    current_driver
                ),
                &supported,
                || Ok(HostMemoryInfo {
                    total_bytes: 32_000_000_000,
                    available_bytes: 10_000_000_000,
                }),
            ),
            Err(CudaServingDeviceError::HostMemoryNotSufficient(_))
        ));

        let ResolvedDeviceHardware {
            device_profile: verified_profile,
            hardware_capabilities: verified_caps,
        } = resolve_device_hardware(
            sample_properties(
                "NVIDIA GeForce RTX 5090",
                12,
                0,
                33_730_658_304,
                current_driver,
            ),
            &supported,
            || {
                Ok(HostMemoryInfo {
                    total_bytes: 32_212_254_720,
                    available_bytes: 28_000_000_000,
                })
            },
        )
        .unwrap();
        assert_eq!(
            verified_profile.origin,
            DeviceProfileOrigin::VerifiedStaticProfile
        );
        assert_eq!(
            verified_profile.host_pinned_memory_budget_bytes(),
            verified_caps.host_pinned_memory_budget_bytes
        );
    }

    #[test]
    fn resolves_probed_profiles_with_host_reserve_and_zero_floor() {
        let supported = SupportedDevices::default();
        let current_driver = CudaVersion {
            major: i32::from(CUBIN_CUDA_MAJOR_VERSION),
            minor: i32::from(CUBIN_CUDA_MINOR_VERSION),
        };

        let ResolvedDeviceHardware {
            device_profile: probed_profile,
            hardware_capabilities: probed_caps,
        } = resolve_device_hardware(
            sample_properties(
                "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                12,
                0,
                101_200_000_000,
                current_driver,
            ),
            &supported,
            || {
                Ok(HostMemoryInfo {
                    total_bytes: 64_000_000_000,
                    available_bytes: 60_000_000_000,
                })
            },
        )
        .unwrap();
        assert_eq!(
            probed_profile.origin,
            DeviceProfileOrigin::ProbedHardwareProfile
        );
        assert_eq!(
            probed_profile.host_pinned_memory_budget_bytes(),
            probed_caps.host_pinned_memory_budget_bytes
        );
        assert_eq!(
            probed_profile.host_pinned_memory_budget_bytes(),
            60_000_000_000 - (60_000_000_000 / 100) * 5
        );

        let ResolvedDeviceHardware {
            device_profile: low_host_profile,
            hardware_capabilities: low_host_caps,
        } = resolve_device_hardware(
            sample_properties(
                "NVIDIA RTX PRO 4000 Blackwell",
                12,
                0,
                25_300_000_000,
                current_driver,
            ),
            &supported,
            || {
                Ok(HostMemoryInfo {
                    total_bytes: 8_000_000_000,
                    available_bytes: 512_000_000,
                })
            },
        )
        .unwrap();
        assert_eq!(
            low_host_profile.origin,
            DeviceProfileOrigin::ProbedHardwareProfile
        );
        assert_eq!(low_host_profile.host_pinned_memory_budget_bytes(), 0);
        assert_eq!(low_host_caps.host_pinned_memory_budget_bytes, 0);
    }
}
