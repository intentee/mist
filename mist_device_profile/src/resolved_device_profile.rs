use std::borrow::Cow;

use crate::device_profile::DeviceProfile;
use crate::device_profile_origin::DeviceProfileOrigin;

/// Concrete device profile resolved at startup from either a verified static profile or probed hardware limits.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolvedDeviceProfile {
    pub device_name: String,
    pub device_memory_budget_bytes: u64,
    pub host_pinned_memory_budget_bytes: u64,
    pub origin: DeviceProfileOrigin,
}

impl DeviceProfile for ResolvedDeviceProfile {
    fn device_name(&self) -> Cow<'_, str> {
        Cow::Borrowed(self.device_name.as_str())
    }

    fn host_pinned_memory_budget_bytes(&self) -> u64 {
        self.host_pinned_memory_budget_bytes
    }

    fn memory_budget_bytes(&self) -> u64 {
        self.device_memory_budget_bytes
    }
}
