use mist_device_profile::device_profile::DeviceProfile;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Rtx5090;

impl DeviceProfile for Rtx5090 {
    fn device_name(&self) -> &'static str {
        "NVIDIA GeForce RTX 5090"
    }

    fn memory_budget_bytes(&self) -> u64 {
        30_064_771_072
    }
}
