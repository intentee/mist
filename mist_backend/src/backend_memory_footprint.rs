use std::num::NonZeroU64;

/// Static device VRAM and page-locked host RAM footprint of a backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackendMemoryFootprint {
    /// Device VRAM bytes for model weights and transient forward-pass workspaces.
    pub weights_and_workspace_bytes: u64,
    /// Device VRAM bytes reserved for captured CUDA graph memory pools.
    pub graph_pool_bytes: u64,
    /// Page-locked host RAM bytes for host-resident weight tables and DMA staging buffers.
    pub host_pinned_memory_bytes: u64,
    /// Device VRAM bytes per attention KV cache page.
    pub bytes_per_kv_page: NonZeroU64,
    /// Device VRAM bytes per contiguous active recurrent-state slot (`0` when recurrent state shares KV pages).
    pub bytes_per_recurrent_state_slot: u64,
    /// Device VRAM bytes per dedicated prefix-snapshot recurrent-state slot (`0` when recurrent state shares KV pages).
    pub bytes_per_recurrent_state_snapshot_slot: u64,
    /// Active dedicated recurrent-state slots reserved in device VRAM.
    pub recurrent_state_slot_count: u64,
    /// Cached prefix-snapshot recurrent-state slots reserved in device VRAM.
    pub recurrent_state_snapshot_slot_count: u64,
}
