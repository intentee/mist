use crate::value_with_error_bound::ValueWithErrorBound;

#[derive(Clone, Debug, PartialEq)]
pub struct DeltaRuleChunkRow {
    pub key: Vec<ValueWithErrorBound>,
    pub log_decay_since_chunk_start: ValueWithErrorBound,
    pub residual_weights: Vec<ValueWithErrorBound>,
    pub residuals: Vec<ValueWithErrorBound>,
    pub deltas: Vec<ValueWithErrorBound>,
}
