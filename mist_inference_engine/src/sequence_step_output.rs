use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_backend::sequence_readout_shape::SequenceReadoutShape;

use crate::sequence_step_commit::SequenceStepCommit;

pub enum SequenceStepOutput {
    NotScheduled,
    Computed {
        commit: SequenceStepCommit,
        readout_output: SequenceReadoutOutput,
    },
}

impl SequenceStepOutput {
    pub const fn readout_shape(&self) -> Option<SequenceReadoutShape> {
        match self {
            Self::NotScheduled => None,
            Self::Computed { readout_output, .. } => Some(readout_output.shape()),
        }
    }
}
