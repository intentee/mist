use thiserror::Error;

#[derive(Debug, Error)]
pub enum SupportedDevicesError {
    #[error(
        "{device_name} reports {total_device_memory_bytes} bytes of VRAM, which does not exceed the {required_reserve_bytes}-byte driver reserve"
    )]
    InsufficientDeviceMemory {
        device_name: String,
        total_device_memory_bytes: u64,
        required_reserve_bytes: u64,
    },
    #[error(
        "{device_name} has CUDA compute capability {compute_capability_major}.{compute_capability_minor}; Mist requires compute capability {supported_compute_capability_major}.{supported_compute_capability_minor} (sm_120a)"
    )]
    UnsupportedComputeCapability {
        device_name: String,
        compute_capability_major: i32,
        compute_capability_minor: i32,
        supported_compute_capability_major: i32,
        supported_compute_capability_minor: i32,
    },
}
