use std::num::NonZeroU32;

use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;

use crate::mid_segment_snapshot_save::MidSegmentSnapshotSave;
use crate::segment_token::SegmentToken;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SequenceSegment<'step> {
    pub first_new_token_offset: u32,
    pub token_count: NonZeroU32,
    pub tokens: Vec<SegmentToken>,
    pub end_of_segment_saves: Vec<&'step RecurrentStateSnapshotSave>,
    pub mid_segment_saves: Vec<MidSegmentSnapshotSave<'step>>,
}
