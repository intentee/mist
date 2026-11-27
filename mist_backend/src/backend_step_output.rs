use crate::sequence_readout_output::SequenceReadoutOutput;

#[derive(Clone, Debug, PartialEq)]
pub struct BackendStepOutput {
    pub sequences: Vec<SequenceReadoutOutput>,
}
