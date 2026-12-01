use std::num::NonZeroU32;

use crate::attention_head_rows::AttentionHeadRows;
use crate::normalize_and_rotate_attention_heads_case::NormalizeAndRotateAttentionHeadsCase;

const HEAD_COLUMN_COUNT: u16 = 256;
const QUERY_HEAD_COUNT: u16 = 2;
const KEY_VALUE_HEAD_COUNT: u16 = 1;
const ROTATED_PAIR_COUNT: u16 = 32;

fn spread_values(count: u16, seed: u16) -> Vec<f32> {
    (0..count)
        .map(|index| f32::from(index.wrapping_add(seed).wrapping_mul(7919) % 2001) / 1000.0 - 1.0)
        .collect()
}

fn non_zero(count: u16) -> NonZeroU32 {
    NonZeroU32::MIN.saturating_add(u32::from(count).saturating_sub(1))
}

#[must_use]
pub fn attention_head_rotation_case(
    token_value_seeds: &[u16],
    positions: Vec<u32>,
) -> NormalizeAndRotateAttentionHeadsCase {
    let heads_of_tokens = |head_count: u16, seed_step: u16| -> Vec<f32> {
        token_value_seeds
            .iter()
            .flat_map(|&seed| {
                spread_values(
                    head_count.saturating_mul(HEAD_COLUMN_COUNT),
                    seed.wrapping_mul(seed_step),
                )
            })
            .collect()
    };

    NormalizeAndRotateAttentionHeadsCase {
        query_heads: AttentionHeadRows {
            heads: heads_of_tokens(QUERY_HEAD_COUNT, 3),
            norm_scale: spread_values(HEAD_COLUMN_COUNT, 5),
            norm_epsilon: 1e-6,
            head_count: non_zero(QUERY_HEAD_COUNT),
        },
        key_heads: AttentionHeadRows {
            heads: heads_of_tokens(KEY_VALUE_HEAD_COUNT, 7),
            norm_scale: spread_values(HEAD_COLUMN_COUNT, 11),
            norm_epsilon: 1e-5,
            head_count: non_zero(KEY_VALUE_HEAD_COUNT),
        },
        positions,
        rotary_base: 10_000_000.0,
        head_column_count: non_zero(HEAD_COLUMN_COUNT),
        rotated_pair_count: non_zero(ROTATED_PAIR_COUNT),
    }
}
