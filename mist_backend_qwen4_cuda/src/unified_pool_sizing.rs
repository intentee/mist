/// Fixed overhead and unified page sizing parameters for a candidate active-slot count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnifiedPoolSizing {
    pub fixed_overhead_bytes: u64,
    pub page_stride_bytes: u64,
    pub pages_per_recurrent_state: u32,
}
