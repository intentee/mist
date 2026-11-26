use crate::planned_sequence::PlannedSequence;
use crate::sequence_segment::SequenceSegment;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RoundSegment<'plan, 'step> {
    pub sequence_index: usize,
    pub planned: &'plan PlannedSequence<'step>,
    pub segment: &'plan SequenceSegment<'step>,
}
