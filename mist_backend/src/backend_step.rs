use crate::scheduled_sequence::ScheduledSequence;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackendStep {
    pub sequences: Vec<ScheduledSequence>,
}
