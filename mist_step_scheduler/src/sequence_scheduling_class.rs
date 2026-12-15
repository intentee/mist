/// Scheduling class differentiating standard completions from single-pass decision branches.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SequenceSchedulingClass {
    Completion,
    Decision,
}
