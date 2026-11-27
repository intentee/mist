use mist_readout_program::readout_program::ReadoutProgram;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaHiddenStateReadout {
    FinalHiddenStates,
    Program(ReadoutProgram),
}
