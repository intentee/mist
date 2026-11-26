use crate::sequence_step_commit::SequenceStepCommit;

pub enum StepParticipation {
    Idle,
    Scheduled(SequenceStepCommit),
}
