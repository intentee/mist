use std::collections::BTreeSet;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;

/// Target representation for one readout row produced by a sub-round.
#[derive(Clone, Debug)]
pub enum ReadoutTarget {
    FullLogits,
    HighestLogit,
    FilteredHighestLogit {
        disallowed_token_ids: Arc<BTreeSet<u32>>,
    },
    SampledToken {
        sampling: RowSamplingMode,
        allowed_token_mask: Option<Arc<AllowedTokenIdSet>>,
        disallowed_token_ids: Arc<BTreeSet<u32>>,
        sequence_position: u32,
        speculative_draft_token_id: Option<u32>,
    },
}
