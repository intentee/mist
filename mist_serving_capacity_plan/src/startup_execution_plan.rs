use std::num::NonZeroU32;
use std::num::NonZeroU64;

use crate::embedding_placement::EmbeddingPlacement;
use crate::sla_compliance_warning::SlaComplianceWarning;
use crate::weight_compression::WeightCompression;

/// Deterministic execution layout selected before weight loading for `--active-slots N`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StartupExecutionPlan {
    pub active_slots: NonZeroU32,
    pub embedding_placement: EmbeddingPlacement,
    pub weight_compression: WeightCompression,
    pub kv_page_count: NonZeroU32,
    pub served_context_tokens: u64,
    pub max_prompt_tokens: u64,
    pub guaranteed_unshared_tokens_per_slot: u64,
    pub predicted_decode_millitokens_per_second_per_slot: u64,
    pub mtp_draft_kv_window_tokens: u64,
    pub required_host_pinned_bytes: u64,
    pub device_weights_bytes: u64,
    pub max_kv_pages_per_sequence: NonZeroU64,
    pub sla_warning: Option<SlaComplianceWarning>,
}
