use std::fmt::Debug;

pub trait DeviceProfile: Debug + Sync {
    fn device_name(&self) -> &'static str;

    fn memory_budget_bytes(&self) -> u64;
}
