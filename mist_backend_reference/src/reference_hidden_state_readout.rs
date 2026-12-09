use mist_decision_head_program_reference::reference_readout_program::ReferenceReadoutProgram;

#[derive(Clone, Debug, PartialEq)]
pub enum ReferenceHiddenStateReadout {
    FinalHiddenStates,
    Program(ReferenceReadoutProgram),
}
