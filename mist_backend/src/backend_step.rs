use crate::scheduled_sequence::ScheduledSequence;
use crate::sequence_readout::SequenceReadout;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackendStep {
    pub sequences: Vec<ScheduledSequence>,
}

impl BackendStep {
    #[must_use]
    pub fn has_speculative_verify(&self) -> bool {
        self.sequences
            .iter()
            .any(|ScheduledSequence { readout, .. }| {
                matches!(
                    readout,
                    SequenceReadout::EveryNewTokenSpeculativeVerify { .. }
                )
            })
    }
}
