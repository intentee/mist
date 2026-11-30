use crate::value_with_error_bound::ValueWithErrorBound;

#[derive(Clone, Debug, PartialEq)]
pub struct DeltaRuleReplayToken {
    pub position: u32,
    pub key: Vec<ValueWithErrorBound>,
    pub query: Vec<ValueWithErrorBound>,
    pub value: Vec<ValueWithErrorBound>,
    pub log_decay: ValueWithErrorBound,
    pub beta: ValueWithErrorBound,
}
