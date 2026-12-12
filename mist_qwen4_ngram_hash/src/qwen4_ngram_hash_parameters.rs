use mist_qwen4_checkpoint_schema::constants::END_OF_TEXT_TOKEN_ID;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_OFFSETS;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_VOCAB_SIZES;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEADS_PER_ORDER;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_TOKEN_MULTIPLIERS;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_TOTAL_ROWS;

use crate::qwen4_ngram_hash_error::Qwen4NgramHashError;

/// Validated multiplicative-XOR bigram/trigram suffix hashing parameters for Qwen4 PLE.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen4NgramHashParameters {
    pub ngram_token_multipliers: [i64; 3],
    pub head_offsets: [i64; PLE_NGRAM_HEAD_COUNT],
    pub head_vocab_sizes: [i64; PLE_NGRAM_HEAD_COUNT],
    pub eos_token_id: u32,
    pub total_row_count: u64,
}

impl Qwen4NgramHashParameters {
    /// Builds validated hash parameters from checkpoint `I64` buffer slices.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4NgramHashError`] when lengths, signs, cumulative head offsets, or total row capacity are invalid.
    pub fn from_checkpoint_buffers(
        ngram_token_multipliers: &[i64],
        head_offsets: &[i64],
        head_vocab_sizes: &[i64],
        eos_token_id: u32,
        total_row_count: u64,
    ) -> Result<Self, Qwen4NgramHashError> {
        let multipliers: [i64; 3] = ngram_token_multipliers
            .first_chunk::<3>()
            .filter(|_| ngram_token_multipliers.len() == 3)
            .copied()
            .ok_or(Qwen4NgramHashError::BufferLengthMismatch {
                name: "layer_multipliers",
                expected: 3,
                actual: ngram_token_multipliers.len(),
            })?;
        let offsets: [i64; PLE_NGRAM_HEAD_COUNT] = head_offsets
            .first_chunk::<PLE_NGRAM_HEAD_COUNT>()
            .filter(|_| head_offsets.len() == PLE_NGRAM_HEAD_COUNT)
            .copied()
            .ok_or(Qwen4NgramHashError::BufferLengthMismatch {
                name: "ngram_heads_offsets",
                expected: PLE_NGRAM_HEAD_COUNT,
                actual: head_offsets.len(),
            })?;
        let vocab_sizes: [i64; PLE_NGRAM_HEAD_COUNT] = head_vocab_sizes
            .first_chunk::<PLE_NGRAM_HEAD_COUNT>()
            .filter(|_| head_vocab_sizes.len() == PLE_NGRAM_HEAD_COUNT)
            .copied()
            .ok_or(Qwen4NgramHashError::BufferLengthMismatch {
                name: "ngram_heads_vocab_sizes",
                expected: PLE_NGRAM_HEAD_COUNT,
                actual: head_vocab_sizes.len(),
            })?;

        for (multiplier_index, &multiplier) in multipliers.iter().enumerate() {
            if multiplier <= 0 {
                return Err(Qwen4NgramHashError::NonPositiveMultiplier {
                    multiplier_index,
                    multiplier,
                });
            }
        }

        let mut expected_offset: i64 = 0;

        for (head_index, (&offset, &vocab_size)) in offsets.iter().zip(&vocab_sizes).enumerate() {
            if vocab_size <= 0 {
                return Err(Qwen4NgramHashError::NonPositiveHeadVocabSize {
                    head_index,
                    vocab_size,
                });
            }
            if offset != expected_offset {
                return Err(Qwen4NgramHashError::HeadOffsetMismatch {
                    head_index,
                    expected: expected_offset,
                    actual: offset,
                });
            }
            expected_offset = expected_offset.saturating_add(vocab_size);
        }

        let cumulative_vocab_size = u64::try_from(expected_offset).unwrap_or(u64::MAX);
        if cumulative_vocab_size > total_row_count {
            return Err(Qwen4NgramHashError::TableTooSmallForHeads {
                cumulative_vocab_size,
                total_row_count,
            });
        }

        Ok(Self {
            ngram_token_multipliers: multipliers,
            head_offsets: offsets,
            head_vocab_sizes: vocab_sizes,
            eos_token_id,
            total_row_count,
        })
    }

    /// Returns the canonical Qwen4-35B-A3B n-gram hash parameters.
    #[must_use]
    pub const fn qwen4_35b_a3b() -> Self {
        Self {
            ngram_token_multipliers: PLE_NGRAM_TOKEN_MULTIPLIERS,
            head_offsets: PLE_NGRAM_HEAD_OFFSETS,
            head_vocab_sizes: PLE_NGRAM_HEAD_VOCAB_SIZES,
            eos_token_id: END_OF_TEXT_TOKEN_ID,
            total_row_count: PLE_NGRAM_TOTAL_ROWS,
        }
    }

    /// Computes the 16 PLE n-gram row indices per token in `new_tokens` given the sequence's
    /// preceding two tokens `[token_t_minus_2, token_t_minus_1]`, writing directly into
    /// `output_row_ids` and returning the updated trailing two-token context.
    ///
    /// At sequence start, callers pass `[self.eos_token_id, self.eos_token_id]`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4NgramHashError::OutputLengthMismatch`] when `output_row_ids.len() != new_tokens.len()`.
    pub fn hash_sequence_tokens(
        &self,
        preceding_two_tokens: [u32; 2],
        new_tokens: &[u32],
        output_row_ids: &mut [[u64; PLE_NGRAM_HEAD_COUNT]],
    ) -> Result<[u32; 2], Qwen4NgramHashError> {
        if output_row_ids.len() != new_tokens.len() {
            return Err(Qwen4NgramHashError::OutputLengthMismatch {
                token_count: new_tokens.len(),
                output_len: output_row_ids.len(),
            });
        }

        let [mut token_minus_two, mut token_minus_one] = preceding_two_tokens;
        let [multiplier_zero, multiplier_one, multiplier_two] = self.ngram_token_multipliers;
        let bigram_head_count = usize::try_from(PLE_NGRAM_HEADS_PER_ORDER).unwrap_or(0);

        for (&current_token, destination_row_ids) in
            new_tokens.iter().zip(output_row_ids.iter_mut())
        {
            let shift_zero = i64::from(current_token);
            let shift_one = i64::from(token_minus_one);
            let shift_two = i64::from(if token_minus_one == self.eos_token_id {
                self.eos_token_id
            } else {
                token_minus_two
            });
            let mixed_bigram =
                shift_zero.wrapping_mul(multiplier_zero) ^ shift_one.wrapping_mul(multiplier_one);
            let mixed_trigram = mixed_bigram ^ shift_two.wrapping_mul(multiplier_two);

            for (head_index, ((&vocab_size, &offset), destination_row)) in self
                .head_vocab_sizes
                .iter()
                .zip(&self.head_offsets)
                .zip(destination_row_ids.iter_mut())
                .enumerate()
            {
                let mixed = if head_index < bigram_head_count {
                    mixed_bigram
                } else {
                    mixed_trigram
                };
                let head_local_index = mixed.rem_euclid(vocab_size);
                let global_row_index = head_local_index.saturating_add(offset);

                *destination_row = u64::try_from(global_row_index).unwrap_or(0);
            }

            token_minus_two = token_minus_one;
            token_minus_one = current_token;
        }

        Ok([token_minus_two, token_minus_one])
    }

    /// Verifies that these parameters match the canonical Qwen4-35B-A3B checkpoint buffers.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4NgramHashError::CanonicalParametersMismatch`] on any difference.
    pub fn verify_matches_canonical(&self) -> Result<(), Qwen4NgramHashError> {
        if *self == Self::qwen4_35b_a3b() {
            Ok(())
        } else {
            Err(Qwen4NgramHashError::CanonicalParametersMismatch)
        }
    }
}
