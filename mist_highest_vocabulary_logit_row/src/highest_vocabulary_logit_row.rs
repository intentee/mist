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
        row: &[[u8; size_of::<u32>()]; HIGHEST_VOCABULARY_LOGIT_ROW_WORD_COUNT],
    ) -> Self {
        let [
            has_non_finite_logit,
            lowest_non_finite_token_id,
            has_vocabulary_logit,
            token_id,
            logit_bits,
        ] = row.map(u32::from_le_bytes);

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

    /// # Errors
    ///
    /// Returns [`HighestVocabularyLogitRowError::BytesNotWholeRows`] for bytes that are not whole rows of the kernel's output.
    pub fn decoded_rows(bytes: &[u8]) -> Result<Vec<Self>, HighestVocabularyLogitRowError> {
        let (words, word_remainder) = bytes.as_chunks::<{ size_of::<u32>() }>();
        let (rows, row_remainder) = words.as_chunks::<HIGHEST_VOCABULARY_LOGIT_ROW_WORD_COUNT>();

        (word_remainder.is_empty() && row_remainder.is_empty())
            .then(|| rows.iter().map(Self::decoded_row).collect())
            .ok_or(HighestVocabularyLogitRowError::BytesNotWholeRows {
                byte_count: bytes.len(),
            })
    }

    #[must_use]
    pub const fn row_byte_count() -> usize {
        HIGHEST_VOCABULARY_LOGIT_ROW_WORD_COUNT.saturating_mul(size_of::<u32>())
    }
}

#[cfg(test)]
mod tests {
    use super::HighestVocabularyLogitRow;
    use crate::highest_vocabulary_logit_row_error::HighestVocabularyLogitRowError;

    fn row_bytes(words: [u32; 5]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn rows_decode_to_their_outcome() {
        assert_eq!(
            HighestVocabularyLogitRow::decoded_rows(
                &[
                    row_bytes([1, 7, 1, 3, 2.5_f32.to_bits()]),
                    row_bytes([0, 0, 1, 3, 2.5_f32.to_bits()]),
                    row_bytes([0, 0, 0, 0, 0]),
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
            HighestVocabularyLogitRow::decoded_rows(&[0; 21]),
            Err(HighestVocabularyLogitRowError::BytesNotWholeRows { byte_count: 21 })
        ));
    }
}
