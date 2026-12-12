use std::collections::BTreeSet;
use std::sync::Arc;

/// Where each readout row produced by a sub-round belongs in the step's output vectors.
#[derive(Clone, Debug)]
pub struct ReadoutDestination {
    pub step_sequence_index: usize,
    pub return_full_logits: bool,
    pub disallowed_token_ids: Option<Arc<BTreeSet<u32>>>,
}
