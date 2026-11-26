use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;

use crate::sequence_segment::SequenceSegment;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SegmentedSequence<'step> {
    pub initial_saves: Vec<&'step RecurrentStateSnapshotSave>,
    pub segments: Vec<SequenceSegment<'step>>,
}
