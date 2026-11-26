use thiserror::Error;

#[derive(Debug, Error)]
pub enum SupportedDevicesError {
    #[error(
        "{device_name} is not a supported device; supported devices are {supported_device_names:?}"
    )]
    UnsupportedDevice {
        device_name: String,
        supported_device_names: Vec<&'static str>,
    },
}
