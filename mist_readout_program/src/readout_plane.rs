#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadoutPlane {
    FinalHiddenStates,
    StepOutput { step_index: usize },
}
