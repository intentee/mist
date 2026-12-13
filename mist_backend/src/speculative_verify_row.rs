use std::collections::BTreeSet;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpeculativeVerifyRow {
    pub sampling: RowSamplingMode,
    pub allowed_token_mask: Option<Arc<AllowedTokenIdSet>>,
    pub disallowed_token_ids: Arc<BTreeSet<u32>>,
    pub sequence_position: u32,
    pub draft_token_id: Option<u32>,
}
