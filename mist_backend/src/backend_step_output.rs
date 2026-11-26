use crate::sequence_readout_vectors::SequenceReadoutVectors;

#[derive(Clone, Debug, PartialEq)]
pub struct BackendStepOutput {
    pub sequences: Vec<SequenceReadoutVectors>,
}
