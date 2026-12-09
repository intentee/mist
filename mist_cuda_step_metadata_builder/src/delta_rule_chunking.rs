use std::collections::BTreeSet;
use std::iter;
use std::num::NonZeroU32;

use mist_cuda_arena_layout::cuda_decoder_stack_regions::CudaDecoderStackRegions;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeltaRuleChunking {
    NoDeltaRuleLayers,
    Chunked { tokens_per_chunk: NonZeroU32 },
}

impl DeltaRuleChunking {
    #[must_use]
    pub const fn of_decoder_stack<TLayerKeyOrValueSliceOfEveryKvPage>(
        layers: &CudaDecoderStackRegions<TLayerKeyOrValueSliceOfEveryKvPage>,
    ) -> Self {
        match layers {
            CudaDecoderStackRegions::FullAttention(_) => Self::NoDeltaRuleLayers,
            CudaDecoderStackRegions::Hybrid(_) => Self::Chunked {
                tokens_per_chunk: DeltaRuleChunkCoefficients::tokens_per_chunk(),
            },
        }
    }

    #[must_use]
    pub const fn allows_mid_segment_snapshot_at(self, snapshot_token_count: u32) -> bool {
        match self {
            Self::NoDeltaRuleLayers => true,
            Self::Chunked { tokens_per_chunk } => {
                snapshot_token_count.is_multiple_of(tokens_per_chunk.get())
            }
        }
    }

    #[must_use]
    pub fn segment_ends_split_at_last_chunk_starts(
        self,
        first_new_token_position: u32,
        segment_ends: BTreeSet<u32>,
    ) -> BTreeSet<u32> {
        match self {
            Self::NoDeltaRuleLayers => segment_ends,
            Self::Chunked { tokens_per_chunk } => {
                let last_chunk_starts: Vec<u32> = iter::once(0)
                    .chain(segment_ends.iter().copied())
                    .zip(segment_ends.iter().copied())
                    .filter_map(|(segment_start, segment_end)| {
                        let start_position = first_new_token_position.saturating_add(segment_start);
                        let end_position = first_new_token_position.saturating_add(segment_end);
                        let last_chunk_start =
                            end_position.saturating_sub(end_position % tokens_per_chunk);

                        (start_position % tokens_per_chunk != 0
                            && end_position % tokens_per_chunk != 0
                            && last_chunk_start > start_position)
                            .then(|| last_chunk_start.saturating_sub(first_new_token_position))
                    })
                    .collect();

                segment_ends.into_iter().chain(last_chunk_starts).collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroU32;

    use super::DeltaRuleChunking;

    fn eight_token_chunks() -> DeltaRuleChunking {
        DeltaRuleChunking::Chunked {
            tokens_per_chunk: NonZeroU32::new(8).unwrap(),
        }
    }

    #[test]
    fn delta_rule_layers_allow_mid_segment_snapshots_only_at_multiples_of_tokens_per_chunk() {
        assert_eq!(
            [
                eight_token_chunks().allows_mid_segment_snapshot_at(296),
                eight_token_chunks().allows_mid_segment_snapshot_at(301),
            ],
            [true, false]
        );
    }

    #[test]
    fn models_without_delta_rule_layers_allow_mid_segment_snapshots_at_any_position() {
        assert!(DeltaRuleChunking::NoDeltaRuleLayers.allows_mid_segment_snapshot_at(301));
    }

    #[test]
    fn segment_from_inside_a_chunk_to_inside_a_later_chunk_is_split_at_the_last_chunk_start() {
        assert_eq!(
            eight_token_chunks().segment_ends_split_at_last_chunk_starts(301, BTreeSet::from([10])),
            BTreeSet::from([3, 10])
        );
    }

    #[test]
    fn segments_that_start_on_a_chunk_start_or_end_at_a_chunk_end_or_stay_in_their_chunk_are_kept_whole()
     {
        assert_eq!(
            [
                eight_token_chunks()
                    .segment_ends_split_at_last_chunk_starts(296, BTreeSet::from([15])),
                eight_token_chunks()
                    .segment_ends_split_at_last_chunk_starts(301, BTreeSet::from([11])),
                eight_token_chunks()
                    .segment_ends_split_at_last_chunk_starts(301, BTreeSet::from([2])),
            ],
            [
                BTreeSet::from([15]),
                BTreeSet::from([11]),
                BTreeSet::from([2])
            ]
        );
    }
}
