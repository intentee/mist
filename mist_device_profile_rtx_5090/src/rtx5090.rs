use std::borrow::Cow;

use mist_device_profile::device_profile::DeviceProfile;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Rtx5090;

impl DeviceProfile for Rtx5090 {
    fn device_name(&self) -> Cow<'_, str> {
        Cow::Borrowed("NVIDIA GeForce RTX 5090")
    }

    fn host_pinned_memory_budget_bytes(&self) -> u64 {
        23_622_320_128
    }

    fn memory_budget_bytes(&self) -> u64 {
        32_749_125_632
    }
}
