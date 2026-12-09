use mist_decision_head_program_ir::readout_program::ReadoutProgram;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaHiddenStateReadout {
    FinalHiddenStates,
    Program(ReadoutProgram),
}
