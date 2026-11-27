#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadoutPlane {
    FinalHiddenState,
    StepOutput { step_index: usize },
}
