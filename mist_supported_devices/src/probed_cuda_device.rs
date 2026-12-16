/// Probed hardware identity and VRAM capacity of a visible CUDA device.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProbedCudaDevice<'name> {
    pub device_name: &'name str,
    pub compute_capability_major: i32,
    pub compute_capability_minor: i32,
    pub total_device_memory_bytes: u64,
}
