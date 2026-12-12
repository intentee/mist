use std::cmp::Ordering;
use std::num::NonZeroU32;

use crate::constants::HIGHEST_VOCABULARY_LOGIT_ROW_SLICE_COUNT;
use crate::constants::HIGHEST_VOCABULARY_LOGIT_ROW_SLICE_COUNT_USIZE;
use crate::constants::HIGHEST_VOCABULARY_LOGIT_ROW_WORD_COUNT;
use crate::highest_vocabulary_logit_row_error::HighestVocabularyLogitRowError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HighestVocabularyLogitRow {
    Finite { token_id: u32, logit: f32 },
    NonFinite { lowest_non_finite_token_id: u32 },
    NoVocabularyLogit,
}

impl HighestVocabularyLogitRow {
    fn decoded_row(
        slices: &[[[u8; size_of::<u32>()]; HIGHEST_VOCABULARY_LOGIT_ROW_WORD_COUNT];
             HIGHEST_VOCABULARY_LOGIT_ROW_SLICE_COUNT_USIZE],
    ) -> Self {
        slices
            .iter()
            .map(Self::decoded_slice_record)
            .fold(Self::NoVocabularyLogit, Self::merged_with)
    }

    fn decoded_slice_record(
        slice: &[[u8; size_of::<u32>()]; HIGHEST_VOCABULARY_LOGIT_ROW_WORD_COUNT],
    ) -> Self {
        let [
            has_non_finite_logit,
            lowest_non_finite_token_id,
            has_vocabulary_logit,
            token_id,
            logit_bits,
        ] = slice.map(u32::from_le_bytes);

        if has_non_finite_logit != 0 {
            Self::NonFinite {
                lowest_non_finite_token_id,
            }
        } else if has_vocabulary_logit != 0 {
            Self::Finite {
                token_id,
                logit: f32::from_bits(logit_bits),
            }
        } else {
            Self::NoVocabularyLogit
        }
    }

    fn merged_with(self, other: Self) -> Self {
        match (self, other) {
            (
                Self::NonFinite {
                    lowest_non_finite_token_id,
                },
                Self::NonFinite {
                    lowest_non_finite_token_id: other_lowest_non_finite_token_id,
                },
            ) => Self::NonFinite {
                lowest_non_finite_token_id: lowest_non_finite_token_id
                    .min(other_lowest_non_finite_token_id),
            },
            (non_finite @ Self::NonFinite { .. }, _) | (_, non_finite @ Self::NonFinite { .. }) => {
                non_finite
            }
            (
                Self::Finite { token_id, logit },
                Self::Finite {
                    token_id: other_token_id,
                    logit: other_logit,
                },
            ) => match other_logit.partial_cmp(&logit) {
                Some(Ordering::Greater) => other,
                Some(Ordering::Equal) if other_token_id < token_id => other,
                Some(Ordering::Equal | Ordering::Less) | None => self,
            },
            (finite @ Self::Finite { .. }, Self::NoVocabularyLogit)
            | (Self::NoVocabularyLogit, finite @ Self::Finite { .. }) => finite,
            (Self::NoVocabularyLogit, Self::NoVocabularyLogit) => Self::NoVocabularyLogit,
        }
    }

    /// # Errors
    ///
    /// Returns [`HighestVocabularyLogitRowError::BytesNotWholeRows`] for bytes that are not whole rows of the kernel's output.
    pub fn decoded_rows(bytes: &[u8]) -> Result<Vec<Self>, HighestVocabularyLogitRowError> {
        let (words, word_remainder) = bytes.as_chunks::<{ size_of::<u32>() }>();
        let (slices, slice_remainder) =
            words.as_chunks::<HIGHEST_VOCABULARY_LOGIT_ROW_WORD_COUNT>();
        let (rows, row_remainder) =
            slices.as_chunks::<HIGHEST_VOCABULARY_LOGIT_ROW_SLICE_COUNT_USIZE>();

        (word_remainder.is_empty() && slice_remainder.is_empty() && row_remainder.is_empty())
            .then(|| rows.iter().map(Self::decoded_row).collect())
            .ok_or(HighestVocabularyLogitRowError::BytesNotWholeRows {
                byte_count: bytes.len(),
            })
    }

    #[must_use]
    pub const fn row_byte_count() -> usize {
        (Self::slice_count().get() as usize)
            .saturating_mul(HIGHEST_VOCABULARY_LOGIT_ROW_WORD_COUNT)
            .saturating_mul(size_of::<u32>())
    }

    #[must_use]
    pub const fn slice_count() -> NonZeroU32 {
        HIGHEST_VOCABULARY_LOGIT_ROW_SLICE_COUNT
    }
}

#[cfg(test)]
mod tests {
    use std::iter;

    use super::HighestVocabularyLogitRow;
    use crate::constants::HIGHEST_VOCABULARY_LOGIT_ROW_SLICE_COUNT_USIZE;
    use crate::highest_vocabulary_logit_row_error::HighestVocabularyLogitRowError;

    fn row_bytes(slices: &[[u32; 5]]) -> Vec<u8> {
        slices
            .iter()
            .chain(iter::repeat_n(
                &[0, 0, 0, 0, 0],
                HIGHEST_VOCABULARY_LOGIT_ROW_SLICE_COUNT_USIZE.saturating_sub(slices.len()),
            ))
            .flat_map(|words| words.iter().flat_map(|word| word.to_le_bytes()))
            .collect()
    }

    #[test]
    fn row_byte_count_matches_one_encoded_row() {
        assert_eq!(
            HighestVocabularyLogitRow::row_byte_count(),
            row_bytes(&[]).len()
        );
        assert_eq!(
            HighestVocabularyLogitRow::slice_count().get() as usize,
            HIGHEST_VOCABULARY_LOGIT_ROW_SLICE_COUNT_USIZE
        );
    }

    #[test]
    fn rows_decode_to_the_outcome_of_their_slices() {
        assert_eq!(
            HighestVocabularyLogitRow::decoded_rows(
                &[
                    row_bytes(&[
                        [0, 0, 1, 3, 2.5_f32.to_bits()],
                        [1, 9, 0, 0, 0],
                        [1, 7, 1, 1, 9.0_f32.to_bits()]
                    ]),
                    row_bytes(&[
                        [0, 0, 1, 8, 1.5_f32.to_bits()],
                        [0, 0, 1, 5, 2.5_f32.to_bits()],
                        [0, 0, 1, 3, 2.5_f32.to_bits()],
                        [0, 0, 1, 9, 0.5_f32.to_bits()]
                    ]),
                    row_bytes(&[]),
                ]
                .concat()
            )
            .unwrap(),
            [
                HighestVocabularyLogitRow::NonFinite {
                    lowest_non_finite_token_id: 7
                },
                HighestVocabularyLogitRow::Finite {
                    token_id: 3,
                    logit: 2.5
                },
                HighestVocabularyLogitRow::NoVocabularyLogit,
            ]
        );
    }

    #[test]
    fn bytes_that_are_not_whole_rows_are_rejected() {
        assert!(matches!(
            HighestVocabularyLogitRow::decoded_rows(&[0; 20]),
            Err(HighestVocabularyLogitRowError::BytesNotWholeRows { byte_count: 20 })
        ));
    }
}
