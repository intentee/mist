#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SequenceReadout {
    EveryNewTokenLogits,
    FinalHiddenStates { new_token_offsets: Vec<u32> },
    LastNewTokenLogits,
    Nothing,
}

impl SequenceReadout {
    #[must_use]
    pub fn vector_count(&self, new_token_count: usize) -> usize {
        match self {
            Self::EveryNewTokenLogits => new_token_count,
            Self::FinalHiddenStates { new_token_offsets } => new_token_offsets.len(),
            Self::LastNewTokenLogits => new_token_count.min(1),
            Self::Nothing => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SequenceReadout;

    #[test]
    fn readout_yields_one_vector_per_requested_row() {
        assert_eq!(
            [
                SequenceReadout::EveryNewTokenLogits,
                SequenceReadout::FinalHiddenStates {
                    new_token_offsets: vec![0, 2],
                },
                SequenceReadout::LastNewTokenLogits,
                SequenceReadout::Nothing,
            ]
            .map(|readout| readout.vector_count(3)),
            [3, 2, 1, 0]
        );
    }
}
