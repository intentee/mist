use crate::pending_sequence::PendingSequence;
use crate::releasable_sequence_memory::ReleasableSequenceMemory;

pub struct PreemptedSequence<TTokenConstraint> {
    pub pending_sequence: PendingSequence<TTokenConstraint>,
    pub releasable_memory: ReleasableSequenceMemory,
    pub current_token_count: usize,
}
