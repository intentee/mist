use crate::reasoning_effort_request::ReasoningEffortRequest;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThinkingMode {
    Enabled(ReasoningEffortRequest),
    Disabled,
}
