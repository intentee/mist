use std::borrow::Cow;
use std::fmt::Debug;

pub trait DeviceProfile: Debug + Send + Sync {
    /// Device name matched or probed at startup.
    fn device_name(&self) -> Cow<'_, str>;

    /// Page-locked host RAM budget in bytes reserved for host-resident tables and staging.
    fn host_pinned_memory_budget_bytes(&self) -> u64;

    /// Device VRAM budget in bytes reserved for model weights, workspace, and caches.
    fn memory_budget_bytes(&self) -> u64;
}
