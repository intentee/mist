use std::num::NonZeroU32;

use mist_cuda_paged_attention_kernels::attend_heads::AttendHeads;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoundKeySplits {
    pub token_key_split_offsets: Vec<u32>,
    pub key_split_thread_blocks_per_token: NonZeroU32,
}

impl RoundKeySplits {
    #[must_use]
    pub fn of_round(
        token_positions: &[u32],
        attention_query_tile_count: usize,
        record_capacity: NonZeroU32,
    ) -> Self {
        let token_key_split_counts: Vec<NonZeroU32> = token_positions
            .iter()
            .map(|&position| AttendHeads::key_split_count_of_position(position))
            .collect();
        let most_key_splits_of_a_token = token_key_split_counts
            .iter()
            .fold(NonZeroU32::MIN, |most, &count| most.max(count));
        let total_key_splits = token_key_split_counts.iter().fold(0_u64, |total, count| {
            total.saturating_add(u64::from(count.get()))
        });
        let token_key_split_offsets = token_key_split_counts
            .iter()
            .scan(0_u32, |next_offset, count| {
                let offset = *next_offset;

                *next_offset = next_offset.saturating_add(count.get());

                Some(offset)
            })
            .collect();
        let splits_keys = attention_query_tile_count == token_positions.len()
            && most_key_splits_of_a_token > NonZeroU32::MIN
            && total_key_splits <= u64::from(record_capacity.get());

        Self {
            token_key_split_offsets,
            key_split_thread_blocks_per_token: if splits_keys {
                most_key_splits_of_a_token
            } else {
                NonZeroU32::MIN
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::RoundKeySplits;

    #[test]
    fn decode_round_whose_tokens_span_several_key_splits_splits_their_keys_across_blocks() {
        assert_eq!(
            RoundKeySplits::of_round(&[1100, 600, 300], 3, NonZeroU32::new(6).unwrap()),
            RoundKeySplits {
                token_key_split_offsets: vec![0, 3, 5],
                key_split_thread_blocks_per_token: NonZeroU32::new(3).unwrap(),
            }
        );
    }

    #[test]
    fn decode_round_within_one_key_split_keeps_its_keys_within_blocks() {
        assert_eq!(
            RoundKeySplits::of_round(&[511, 20], 2, NonZeroU32::new(6).unwrap())
                .key_split_thread_blocks_per_token,
            NonZeroU32::MIN
        );
    }

    #[test]
    fn round_with_a_longer_query_tile_keeps_its_keys_within_blocks() {
        assert_eq!(
            RoundKeySplits::of_round(&[1100, 1101], 1, NonZeroU32::new(6).unwrap())
                .key_split_thread_blocks_per_token,
            NonZeroU32::MIN
        );
    }

    #[test]
    fn decode_round_whose_key_splits_pass_the_record_capacity_keeps_its_keys_within_blocks() {
        assert_eq!(
            RoundKeySplits::of_round(&[1100, 1100], 2, NonZeroU32::new(5).unwrap())
                .key_split_thread_blocks_per_token,
            NonZeroU32::MIN
        );
    }
}
