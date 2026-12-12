use crate::releasable_sequence_memory::ReleasableSequenceMemory;

pub enum SequenceAdvance<TSequence> {
    Continuing(TSequence),
    Ended(ReleasableSequenceMemory),
}

impl<TSequence> SequenceAdvance<TSequence> {
    pub fn continuing_as<TWrapped>(
        self,
        wrap: impl FnOnce(TSequence) -> TWrapped,
    ) -> SequenceAdvance<TWrapped> {
        match self {
            Self::Continuing(sequence) => SequenceAdvance::Continuing(wrap(sequence)),
            Self::Ended(finished_sequence_memory) => {
                SequenceAdvance::Ended(finished_sequence_memory)
            }
        }
    }
}
