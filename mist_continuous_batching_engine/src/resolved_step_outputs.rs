use mist_backend::speculative_verification_commit::SpeculativeVerificationCommit;

use crate::sequence_step_output::SequenceStepOutput;

pub struct ResolvedStepOutputs {
    pub sequence_step_outputs: Vec<SequenceStepOutput>,
    pub verify_commits: Vec<SpeculativeVerificationCommit>,
}
