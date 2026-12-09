use crate::value_with_error_bound::ValueWithErrorBound;

#[derive(Clone, Debug, PartialEq)]
pub struct DeltaRuleRowCoefficients {
    pub log_decay_since_chunk_start: ValueWithErrorBound,
    pub decay_since_chunk_start: ValueWithErrorBound,
    pub decays_since_earlier_rows: Vec<ValueWithErrorBound>,
    pub key_coefficients: Vec<ValueWithErrorBound>,
    pub query_coefficients: Vec<ValueWithErrorBound>,
}
