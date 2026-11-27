use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;

use crate::supported_devices_error::SupportedDevicesError;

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
    /// # Errors
    ///
    /// Returns [`SupportedDevicesError::UnsupportedDevice`] when no supported profile describes a device of this name.
    pub fn device_profile(
        &self,
        device_name: &str,
    ) -> Result<&dyn DeviceProfile, SupportedDevicesError> {
        self.profiles
            .iter()
            .find(|profile| profile.device_name() == device_name)
            .map(AsRef::as_ref)
            .ok_or_else(|| SupportedDevicesError::UnsupportedDevice {
                device_name: device_name.to_owned(),
                supported_device_names: self
                    .profiles
                    .iter()
                    .map(|profile| profile.device_name())
                    .collect(),
            })
    }
}

#[cfg(test)]
mod tests {
    use mist_device_profile::device_profile::DeviceProfile;
    use mist_device_profile_rtx_5090::rtx5090::Rtx5090;

    use super::SupportedDevices;
    use crate::supported_devices_error::SupportedDevicesError;

    #[test]
    fn rtx_5090_name_selects_its_profile() {
        assert_eq!(
            SupportedDevices::default()
                .device_profile(Rtx5090.device_name())
                .unwrap()
                .memory_budget_bytes(),
            Rtx5090.memory_budget_bytes()
        );
    }

    #[test]
    fn device_of_another_name_is_unsupported() {
        assert!(matches!(
            SupportedDevices::default().device_profile("NVIDIA GeForce RTX 4090"),
            Err(SupportedDevicesError::UnsupportedDevice {
                device_name,
                supported_device_names,
            }) if device_name == "NVIDIA GeForce RTX 4090"
                && supported_device_names == vec![Rtx5090.device_name()]
        ));
    }
}
