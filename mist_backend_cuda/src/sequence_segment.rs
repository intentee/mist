use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;

use crate::segment_token::SegmentToken;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SequenceSegment<'step> {
    pub first_new_token_offset: u32,
    pub token_count: u32,
    pub tokens: Vec<SegmentToken>,
    pub saves: Vec<&'step RecurrentStateSnapshotSave>,
}
