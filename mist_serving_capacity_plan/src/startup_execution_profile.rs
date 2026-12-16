use std::num::NonZeroU32;
use std::num::NonZeroU64;

/// Exact model memory and steady-state decode roofline parameters for startup planning.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StartupExecutionProfile {
    pub served_model_id: &'static str,
    pub declared_context_tokens: u64,
    pub tokens_per_kv_page: NonZeroU64,
    pub bytes_per_kv_page: NonZeroU64,
    pub kv_pages_per_recurrent_state: u64,
    pub bytes_per_active_slot: u64,
    pub base_device_weights_bytes: u64,
    pub embed_tokens_bytes: u64,
    pub dfloat11_net_device_memory_savings_bytes: u64,
    pub base_host_pinned_bytes: u64,
    pub workspace_and_graph_base_bytes: u64,
    pub workspace_bytes_per_active_slot: u64,
    pub mtp_draft_kv_window_tokens: u64,
    /// Multiprocessor (SM) count of the reference GPU on which per-slot compute and `DFloat11` decode latencies were calibrated.
    pub reference_multiprocessor_count: NonZeroU32,
    pub steady_state_weight_bytes_read_per_step: u64,
    pub steady_state_kv_bytes_read_per_slot_per_step: u64,
    pub steady_state_fixed_launch_overhead_nanoseconds_per_step: u64,
    pub steady_state_compute_nanoseconds_per_slot_per_step: u64,
    pub dfloat11_decode_step_overhead_nanoseconds: u64,
    pub mapped_pinned_host_embedding_step_overhead_nanoseconds: u64,
    pub expected_accepted_millitokens_per_step: u64,
}
