use mist_backend::sequence_readout_output::SequenceReadoutOutput;

use crate::resolved_speculative_outcome::ResolvedSpeculativeOutcome;
use crate::sequence_step_commit::SequenceStepCommit;

pub struct SequenceStepOutput {
    pub sequence_index: usize,
    pub commit: SequenceStepCommit,
    pub readout_output: SequenceReadoutOutput,
    pub speculative_outcome: Option<ResolvedSpeculativeOutcome>,
}
