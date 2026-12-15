use std::collections::BTreeSet;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;

use crate::sequence_readout_shape::SequenceReadoutShape;
use crate::speculative_verify_row::SpeculativeVerifyRow;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SequenceReadout {
    EveryNewTokenLogits,
    EveryNewTokenSpeculativeVerify {
        rows: Vec<SpeculativeVerifyRow>,
    },
    LastNewTokenFilteredArgmaxAndLogit {
        disallowed_token_ids: Arc<BTreeSet<u32>>,
    },
    LastNewTokenHighestVocabularyLogit,
    LastNewTokenLogits,
    LastNewTokenSampled {
        sampling: RowSamplingMode,
        allowed_token_mask: Option<Arc<AllowedTokenIdSet>>,
        disallowed_token_ids: Arc<BTreeSet<u32>>,
        sequence_position: u32,
    },
    LastNewTokenSelectedLogits {
        token_ids: Arc<[u32]>,
    },
    Nothing,
}

impl SequenceReadout {
    #[must_use]
    pub fn output_shape(&self, new_token_count: usize) -> SequenceReadoutShape {
        let last_new_token_count = new_token_count.min(1);

        match self {
            Self::EveryNewTokenLogits => SequenceReadoutShape {
                vectors: new_token_count,
                highest_vocabulary_logits: 0,
                sampled_token_logits: 0,
                selected_token_logit_rows: 0,
            },
            Self::EveryNewTokenSpeculativeVerify { rows } => SequenceReadoutShape {
                vectors: 0,
                highest_vocabulary_logits: 0,
                sampled_token_logits: rows.len(),
                selected_token_logit_rows: 0,
            },
            Self::LastNewTokenFilteredArgmaxAndLogit { .. }
            | Self::LastNewTokenHighestVocabularyLogit => SequenceReadoutShape {
                vectors: 0,
                highest_vocabulary_logits: last_new_token_count,
                sampled_token_logits: 0,
                selected_token_logit_rows: 0,
            },
            Self::LastNewTokenLogits => SequenceReadoutShape {
                vectors: last_new_token_count,
                highest_vocabulary_logits: 0,
                sampled_token_logits: 0,
                selected_token_logit_rows: 0,
            },
            Self::LastNewTokenSampled { .. } => SequenceReadoutShape {
                vectors: 0,
                highest_vocabulary_logits: 0,
                sampled_token_logits: last_new_token_count,
                selected_token_logit_rows: 0,
            },
            Self::LastNewTokenSelectedLogits { .. } => SequenceReadoutShape {
                vectors: 0,
                highest_vocabulary_logits: 0,
                sampled_token_logits: 0,
                selected_token_logit_rows: last_new_token_count,
            },
            Self::Nothing => SequenceReadoutShape {
                vectors: 0,
                highest_vocabulary_logits: 0,
                sampled_token_logits: 0,
                selected_token_logit_rows: 0,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use mist_token_sampler::row_sampling_mode::RowSamplingMode;

    use super::SequenceReadout;
    use crate::sequence_readout_shape::SequenceReadoutShape;
    use crate::speculative_verify_row::SpeculativeVerifyRow;

    #[test]
    fn readout_yields_one_output_per_requested_row() {
        assert_eq!(
            [
                SequenceReadout::EveryNewTokenLogits,
                SequenceReadout::EveryNewTokenSpeculativeVerify {
                    rows: vec![
                        SpeculativeVerifyRow {
                            sampling: RowSamplingMode::Greedy,
                            allowed_token_mask: None,
                            disallowed_token_ids: Arc::new(BTreeSet::new()),
                            sequence_position: 0,
                            draft_token_id: Some(1),
                        },
                        SpeculativeVerifyRow {
                            sampling: RowSamplingMode::Greedy,
                            allowed_token_mask: None,
                            disallowed_token_ids: Arc::new(BTreeSet::new()),
                            sequence_position: 1,
                            draft_token_id: None,
                        },
                    ],
                },
                SequenceReadout::LastNewTokenFilteredArgmaxAndLogit {
                    disallowed_token_ids: Arc::new(BTreeSet::from([1])),
                },
                SequenceReadout::LastNewTokenHighestVocabularyLogit,
                SequenceReadout::LastNewTokenLogits,
                SequenceReadout::LastNewTokenSampled {
                    sampling: RowSamplingMode::Greedy,
                    allowed_token_mask: None,
                    disallowed_token_ids: Arc::new(BTreeSet::new()),
                    sequence_position: 0,
                },
                SequenceReadout::LastNewTokenSelectedLogits {
                    token_ids: Arc::from([1_u32, 2]),
                },
                SequenceReadout::Nothing,
            ]
            .map(|readout| readout.output_shape(3)),
            [
                [3, 0, 0, 0],
                [0, 0, 2, 0],
                [0, 1, 0, 0],
                [0, 1, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
                [0, 0, 0, 0]
            ]
            .map(
                |[
                    vectors,
                    highest_vocabulary_logits,
                    sampled_token_logits,
                    selected_token_logit_rows,
                ]| SequenceReadoutShape {
                    vectors,
                    highest_vocabulary_logits,
                    sampled_token_logits,
                    selected_token_logit_rows,
                },
            )
        );
    }
}
