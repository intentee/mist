use std::sync::Arc;

/// Output routing metadata for one selective option-logit readout row in a sub-round.
#[derive(Clone, Debug)]
pub struct SelectedReadoutDestination {
    pub step_sequence_index: usize,
    pub token_ids: Arc<[u32]>,
    pub union_column_indices: Vec<usize>,
}
