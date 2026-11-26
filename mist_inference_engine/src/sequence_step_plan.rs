use mist_backend::scheduled_sequence::ScheduledSequence;

use crate::sequence_step_commit::SequenceStepCommit;

pub struct SequenceStepPlan {
    pub scheduled_sequence: ScheduledSequence,
    pub commit: SequenceStepCommit,
}
