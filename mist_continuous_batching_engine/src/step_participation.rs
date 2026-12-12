use crate::sequence_step_commit::SequenceStepCommit;

pub struct StepParticipation {
    pub sequence_index: usize,
    pub commit: SequenceStepCommit,
}
