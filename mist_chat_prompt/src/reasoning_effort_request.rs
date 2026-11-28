use crate::reasoning_effort::ReasoningEffort;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReasoningEffortRequest {
    NotRequested,
    Requested(ReasoningEffort),
}
