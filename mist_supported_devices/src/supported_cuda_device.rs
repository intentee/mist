use std::num::NonZeroU64;

use mist_device_profile::device_profile_origin::DeviceProfileOrigin;
use mist_device_profile::resolved_device_profile::ResolvedDeviceProfile;

/// Minimum OS host RAM headroom reserved below `MemAvailable` on unverified CC 12.0 GPUs (1 GiB).
const MINIMUM_HOST_MEMORY_RESERVE_BYTES: u64 = 1_073_741_824;
/// Percentage of usable host RAM reserved for OS headroom on unverified CC 12.0 GPUs.
const HOST_MEMORY_RESERVE_PERCENT_NUMERATOR: u64 = 5;
const RESERVE_PERCENT_DENOMINATOR: NonZeroU64 = NonZeroU64::MIN.saturating_add(99);

/// A CUDA device verified to be Compute Capability `12.0` with a usable VRAM budget.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SupportedCudaDevice {
    pub(crate) device_name: String,
    pub(crate) device_memory_budget_bytes: u64,
    pub(crate) static_host_pinned_memory_budget_bytes: Option<u64>,
    pub(crate) origin: DeviceProfileOrigin,
}

impl SupportedCudaDevice {
    /// Returns the validated GPU VRAM budget in bytes before probing host memory.
    #[must_use]
    pub const fn device_memory_budget_bytes(&self) -> u64 {
        self.device_memory_budget_bytes
    }

    /// Combines this validated GPU with host memory limits into a [`ResolvedDeviceProfile`].
    #[must_use]
    pub fn resolve_profile(
        self,
        host_total_memory_bytes: u64,
        host_available_memory_bytes: u64,
    ) -> ResolvedDeviceProfile {
        let Self {
            device_name,
            device_memory_budget_bytes,
            static_host_pinned_memory_budget_bytes,
            origin,
        } = self;
        let host_pinned_memory_budget_bytes = static_host_pinned_memory_budget_bytes
            .unwrap_or_else(|| {
                let usable_host_bytes = host_available_memory_bytes.min(host_total_memory_bytes);
                let proportional_host_reserve = (usable_host_bytes / RESERVE_PERCENT_DENOMINATOR)
                    .saturating_mul(HOST_MEMORY_RESERVE_PERCENT_NUMERATOR);
                let host_reserve_bytes =
                    MINIMUM_HOST_MEMORY_RESERVE_BYTES.max(proportional_host_reserve);
                usable_host_bytes.saturating_sub(host_reserve_bytes)
            });

        ResolvedDeviceProfile {
            device_name,
            device_memory_budget_bytes,
            host_pinned_memory_budget_bytes,
            origin,
        }
    }
}
