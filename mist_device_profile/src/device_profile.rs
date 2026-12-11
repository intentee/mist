use std::fmt::Debug;

pub trait DeviceProfile: Debug + Send + Sync {
    /// Exact CUDA device name matched at startup.
    fn device_name(&self) -> &'static str;

    /// Fixed page-locked host RAM budget in bytes reserved for host-resident tables and staging.
    fn host_pinned_memory_budget_bytes(&self) -> u64;

    /// Fixed device VRAM budget in bytes reserved for model weights, workspace, and caches.
    fn memory_budget_bytes(&self) -> u64;
}
