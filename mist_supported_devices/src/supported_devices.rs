use std::num::NonZeroU64;

use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile::device_profile_origin::DeviceProfileOrigin;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;

use crate::probed_cuda_device::ProbedCudaDevice;
use crate::supported_cuda_device::SupportedCudaDevice;
use crate::supported_devices_error::SupportedDevicesError;

/// Major CUDA compute capability compiled into Mist's `sm_120a` cubins.
const SUPPORTED_COMPUTE_CAPABILITY_MAJOR: i32 = 12;
/// Minor CUDA compute capability compiled into Mist's `sm_120a` cubins.
const SUPPORTED_COMPUTE_CAPABILITY_MINOR: i32 = 0;
/// Minimum headroom reserved below `cuDeviceTotalMem_v2` for CUDA context and allocator overhead (1 GiB).
const MINIMUM_DEVICE_MEMORY_RESERVE_BYTES: u64 = 1_073_741_824;
/// Percentage of probed total VRAM reserved on unverified CC 12.0 GPUs (matches RTX 5090's ~2.91% headroom).
const DEVICE_MEMORY_RESERVE_PERCENT_NUMERATOR: u64 = 3;
const RESERVE_PERCENT_DENOMINATOR: NonZeroU64 = NonZeroU64::MIN.saturating_add(99);

#[derive(Debug)]
pub struct SupportedDevices {
    profiles: Vec<Box<dyn DeviceProfile>>,
}

impl Default for SupportedDevices {
    fn default() -> Self {
        Self {
            profiles: vec![Box::new(Rtx5090)],
        }
    }
}

impl SupportedDevices {
    /// Validates a probed CUDA device and derives its GPU VRAM budget.
    ///
    /// Verified devices (such as `NVIDIA GeForce RTX 5090`) use their calibrated static budgets.
    /// Any other Compute Capability `12.0` Blackwell GPU receives a dynamic VRAM budget derived
    /// from `total_device_memory_bytes` minus `max(1 GiB, 3%)`, tagged with
    /// [`DeviceProfileOrigin::ProbedHardwareProfile`].
    ///
    /// # Errors
    ///
    /// Returns [`SupportedDevicesError::UnsupportedComputeCapability`] when the device is not
    /// Compute Capability `12.0`, or [`SupportedDevicesError::InsufficientDeviceMemory`] when an
    /// unverified device has no usable VRAM above the driver reserve.
    pub fn validate_device(
        &self,
        ProbedCudaDevice {
            device_name,
            compute_capability_major,
            compute_capability_minor,
            total_device_memory_bytes,
        }: ProbedCudaDevice<'_>,
    ) -> Result<SupportedCudaDevice, SupportedDevicesError> {
        if compute_capability_major != SUPPORTED_COMPUTE_CAPABILITY_MAJOR
            || compute_capability_minor != SUPPORTED_COMPUTE_CAPABILITY_MINOR
        {
            return Err(SupportedDevicesError::UnsupportedComputeCapability {
                device_name: device_name.to_owned(),
                compute_capability_major,
                compute_capability_minor,
                supported_compute_capability_major: SUPPORTED_COMPUTE_CAPABILITY_MAJOR,
                supported_compute_capability_minor: SUPPORTED_COMPUTE_CAPABILITY_MINOR,
            });
        }

        if let Some(verified) = self
            .profiles
            .iter()
            .find(|profile| profile.device_name().as_ref() == device_name)
        {
            return Ok(SupportedCudaDevice {
                device_name: verified.device_name().into_owned(),
                device_memory_budget_bytes: verified.memory_budget_bytes(),
                static_host_pinned_memory_budget_bytes: Some(
                    verified.host_pinned_memory_budget_bytes(),
                ),
                origin: DeviceProfileOrigin::VerifiedStaticProfile,
            });
        }

        let proportional_reserve = (total_device_memory_bytes / RESERVE_PERCENT_DENOMINATOR)
            .saturating_mul(DEVICE_MEMORY_RESERVE_PERCENT_NUMERATOR);
        let reserve_bytes = MINIMUM_DEVICE_MEMORY_RESERVE_BYTES.max(proportional_reserve);
        let device_memory_budget_bytes = total_device_memory_bytes
            .checked_sub(reserve_bytes)
            .filter(|&budget| budget > 0)
            .ok_or_else(|| SupportedDevicesError::InsufficientDeviceMemory {
                device_name: device_name.to_owned(),
                total_device_memory_bytes,
                required_reserve_bytes: reserve_bytes,
            })?;

        Ok(SupportedCudaDevice {
            device_name: device_name.to_owned(),
            device_memory_budget_bytes,
            static_host_pinned_memory_budget_bytes: None,
            origin: DeviceProfileOrigin::ProbedHardwareProfile,
        })
    }
}

#[cfg(test)]
mod tests {
    use mist_device_profile::device_profile::DeviceProfile;
    use mist_device_profile::device_profile_origin::DeviceProfileOrigin;
    use mist_device_profile_rtx_5090::rtx5090::Rtx5090;

    use super::MINIMUM_DEVICE_MEMORY_RESERVE_BYTES;
    use super::SupportedDevices;
    use crate::probed_cuda_device::ProbedCudaDevice;
    use crate::supported_devices_error::SupportedDevicesError;

    #[test]
    fn rtx_5090_selects_verified_profile() {
        let validated = SupportedDevices::default()
            .validate_device(ProbedCudaDevice {
                device_name: Rtx5090.device_name().as_ref(),
                compute_capability_major: 12,
                compute_capability_minor: 0,
                total_device_memory_bytes: 33_730_658_304,
            })
            .unwrap();
        assert_eq!(
            validated.device_memory_budget_bytes(),
            Rtx5090.memory_budget_bytes()
        );
        let resolved = validated.resolve_profile(32_212_254_720, 28_000_000_000);
        assert_eq!(resolved.origin, DeviceProfileOrigin::VerifiedStaticProfile);
        assert_eq!(resolved.device_name(), Rtx5090.device_name());
        assert_eq!(
            resolved.memory_budget_bytes(),
            Rtx5090.memory_budget_bytes()
        );
        assert_eq!(
            resolved.host_pinned_memory_budget_bytes(),
            Rtx5090.host_pinned_memory_budget_bytes()
        );
    }

    #[test]
    fn unverified_cc_12_0_gpus_derive_dynamic_device_and_host_budgets() {
        let devices = SupportedDevices::default();

        let pro_6000 = devices
            .validate_device(ProbedCudaDevice {
                device_name: "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                compute_capability_major: 12,
                compute_capability_minor: 0,
                total_device_memory_bytes: 101_200_000_000,
            })
            .unwrap()
            .resolve_profile(128_000_000_000, 64_000_000_000);
        assert_eq!(pro_6000.origin, DeviceProfileOrigin::ProbedHardwareProfile);
        assert_eq!(
            pro_6000.memory_budget_bytes(),
            101_200_000_000 - (101_200_000_000 / 100) * 3
        );
        assert_eq!(
            pro_6000.host_pinned_memory_budget_bytes(),
            64_000_000_000 - (64_000_000_000 / 100) * 5
        );

        let pro_4000 = devices
            .validate_device(ProbedCudaDevice {
                device_name: "NVIDIA RTX PRO 4000 Blackwell",
                compute_capability_major: 12,
                compute_capability_minor: 0,
                total_device_memory_bytes: 25_300_000_000,
            })
            .unwrap()
            .resolve_profile(32_000_000_000, 36_000_000_000);
        assert_eq!(pro_4000.origin, DeviceProfileOrigin::ProbedHardwareProfile);
        assert_eq!(
            pro_4000.memory_budget_bytes(),
            25_300_000_000 - MINIMUM_DEVICE_MEMORY_RESERVE_BYTES
        );
        assert_eq!(
            pro_4000.host_pinned_memory_budget_bytes(),
            32_000_000_000 - (32_000_000_000 / 100) * 5
        );

        let rtx_5080_low_host = devices
            .validate_device(ProbedCudaDevice {
                device_name: "NVIDIA GeForce RTX 5080",
                compute_capability_major: 12,
                compute_capability_minor: 0,
                total_device_memory_bytes: 16_860_000_000,
            })
            .unwrap()
            .resolve_profile(8_000_000_000, 4_000_000_000);
        assert_eq!(
            rtx_5080_low_host.origin,
            DeviceProfileOrigin::ProbedHardwareProfile
        );
        assert_eq!(
            rtx_5080_low_host.memory_budget_bytes(),
            16_860_000_000 - MINIMUM_DEVICE_MEMORY_RESERVE_BYTES
        );
        assert_eq!(
            rtx_5080_low_host.host_pinned_memory_budget_bytes(),
            4_000_000_000 - 1_073_741_824
        );
    }

    #[test]
    fn non_cc_12_0_devices_are_rejected() {
        let devices = SupportedDevices::default();

        for (device_name, compute_capability_major, compute_capability_minor) in [
            ("NVIDIA GeForce RTX 4090", 8, 9),
            ("NVIDIA H100 80GB HBM3", 9, 0),
            ("NVIDIA B200", 10, 0),
            ("NVIDIA GB10", 12, 1),
        ] {
            assert!(matches!(
                devices.validate_device(ProbedCudaDevice {
                    device_name,
                    compute_capability_major,
                    compute_capability_minor,
                    total_device_memory_bytes: 48_000_000_000,
                }),
                Err(SupportedDevicesError::UnsupportedComputeCapability {
                    device_name: actual_name,
                    compute_capability_major: actual_major,
                    compute_capability_minor: actual_minor,
                    supported_compute_capability_major: 12,
                    supported_compute_capability_minor: 0,
                }) if actual_name == device_name
                    && actual_major == compute_capability_major
                    && actual_minor == compute_capability_minor
            ));
        }
    }

    #[test]
    fn cc_12_0_device_at_or_below_reserve_is_rejected() {
        assert!(matches!(
            SupportedDevices::default().validate_device(ProbedCudaDevice {
                device_name: "Tiny CC 12.0 GPU",
                compute_capability_major: 12,
                compute_capability_minor: 0,
                total_device_memory_bytes: MINIMUM_DEVICE_MEMORY_RESERVE_BYTES,
            }),
            Err(SupportedDevicesError::InsufficientDeviceMemory {
                total_device_memory_bytes,
                required_reserve_bytes,
                ..
            }) if total_device_memory_bytes == MINIMUM_DEVICE_MEMORY_RESERVE_BYTES
                && required_reserve_bytes == MINIMUM_DEVICE_MEMORY_RESERVE_BYTES
        ));
    }
}
