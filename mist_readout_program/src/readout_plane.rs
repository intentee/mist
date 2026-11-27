#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadoutPlane {
    FinalHiddenStates,
    InstructionOutput { instruction_index: usize },
}
