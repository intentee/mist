use std::num::NonZeroU32;
use std::num::NonZeroU64;

/// Once-probed GPU and host hardware capabilities carried through startup planning and loading.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HardwareCapabilities {
    pub device_memory_budget_bytes: u64,
    pub host_pinned_memory_budget_bytes: u64,
    pub host_total_memory_bytes: u64,
    pub host_available_memory_bytes: u64,
    pub device_multiprocessor_count: NonZeroU32,
    pub device_memory_bandwidth_bytes_per_second: NonZeroU64,
    pub device_l2_cache_bytes: u64,
}
