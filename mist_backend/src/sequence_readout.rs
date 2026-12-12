use std::collections::BTreeSet;
use std::sync::Arc;

use crate::sequence_readout_shape::SequenceReadoutShape;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SequenceReadout {
    EveryNewTokenLogits,
    LastNewTokenHighestFilteredVocabularyLogit {
        disallowed_token_ids: Arc<BTreeSet<u32>>,
    },
    LastNewTokenHighestVocabularyLogit,
    LastNewTokenLogits,
    Nothing,
}

impl SequenceReadout {
    #[must_use]
    pub fn output_shape(&self, new_token_count: usize) -> SequenceReadoutShape {
        let last_new_token_count = new_token_count.min(1);

        match self {
            Self::EveryNewTokenLogits => SequenceReadoutShape {
                vector_count: new_token_count,
                highest_vocabulary_logit_count: 0,
            },
            Self::LastNewTokenHighestFilteredVocabularyLogit { .. }
            | Self::LastNewTokenHighestVocabularyLogit => SequenceReadoutShape {
                vector_count: 0,
                highest_vocabulary_logit_count: last_new_token_count,
            },
            Self::LastNewTokenLogits => SequenceReadoutShape {
                vector_count: last_new_token_count,
                highest_vocabulary_logit_count: 0,
            },
            Self::Nothing => SequenceReadoutShape {
                vector_count: 0,
                highest_vocabulary_logit_count: 0,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use super::SequenceReadout;
    use crate::sequence_readout_shape::SequenceReadoutShape;

    #[test]
    fn readout_yields_one_output_per_requested_row() {
        assert_eq!(
            [
                SequenceReadout::EveryNewTokenLogits,
                SequenceReadout::LastNewTokenHighestFilteredVocabularyLogit {
                    disallowed_token_ids: Arc::new(BTreeSet::from([1])),
                },
                SequenceReadout::LastNewTokenHighestVocabularyLogit,
                SequenceReadout::LastNewTokenLogits,
                SequenceReadout::Nothing,
            ]
            .map(|readout| readout.output_shape(3)),
            [[3, 0], [0, 1], [0, 1], [1, 0], [0, 0]].map(
                |[vector_count, highest_vocabulary_logit_count]| SequenceReadoutShape {
                    vector_count,
                    highest_vocabulary_logit_count,
                }
            )
        );
    }
}
