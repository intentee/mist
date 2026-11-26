use std::collections::BTreeMap;

use llguidance::token_bytes_from_tokenizer_json;
use serde::Deserialize;

use mist_token_constraint::allowed_token_id_set::AllowedTokenIdSet;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

use crate::added_token::AddedToken;
use crate::token_byte_table_error::TokenByteTableError;
use crate::token_bytes::TokenBytes;
use crate::tokenizer_added_tokens::TokenizerAddedTokens;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TokenByteTable {
    pub entries: Vec<TokenBytes>,
}

impl TokenByteTable {
    /// # Errors
    ///
    /// Returns the [`TokenByteTableError`] of a tokenizer JSON that cannot be read as byte-level tokens fitting the model's logits.
    pub fn new(
        TokenizerJson {
            tokenizer_path,
            value,
        }: &TokenizerJson,
        logit_count: usize,
    ) -> Result<Self, TokenByteTableError> {
        let TokenizerAddedTokens { added_tokens } = TokenizerAddedTokens::deserialize(value)
            .map_err(|source| TokenByteTableError::AddedTokensUnparsable {
                tokenizer_path: tokenizer_path.clone(),
                source,
            })?;
        let vocabulary_token_bytes = token_bytes_from_tokenizer_json(value).map_err(|source| {
            TokenByteTableError::TokenBytesNotExtractable {
                tokenizer_path: tokenizer_path.clone(),
                source: source.into(),
            }
        })?;

        if vocabulary_token_bytes.len() > logit_count {
            return Err(TokenByteTableError::VocabularyExceedsLogitCount {
                vocabulary_size: vocabulary_token_bytes.len(),
                logit_count,
            });
        }

        let control_token_contents: BTreeMap<usize, String> = added_tokens
            .into_iter()
            .map(|AddedToken { id, content }| (id, content))
            .collect();

        Ok(Self {
            entries: vocabulary_token_bytes
                .into_iter()
                .chain(std::iter::repeat_with(Vec::new))
                .take(logit_count)
                .enumerate()
                .map(|(token_id, bytes)| {
                    control_token_contents.get(&token_id).map_or_else(
                        || {
                            if bytes.is_empty() {
                                TokenBytes::Unassigned
                            } else {
                                TokenBytes::text(bytes)
                            }
                        },
                        |content| TokenBytes::Control {
                            content: content.clone(),
                        },
                    )
                })
                .collect(),
        })
    }

    #[must_use]
    pub fn lowest_vocabulary_token_id(&self) -> Option<u32> {
        (0..)
            .zip(&self.entries)
            .find_map(|(token_id, token_bytes)| {
                (!matches!(token_bytes, TokenBytes::Unassigned)).then_some(token_id)
            })
    }

    /// # Errors
    ///
    /// Returns [`TokenByteTableError::TokenIdOutsideTable`] or [`TokenByteTableError::TokenIdExceedsUsize`] for a token id without an entry.
    pub fn token_bytes(&self, token_id: u32) -> Result<&TokenBytes, TokenByteTableError> {
        usize::try_from(token_id)
            .map_err(TokenByteTableError::TokenIdExceedsUsize)
            .and_then(|token_index| {
                self.entries
                    .get(token_index)
                    .ok_or(TokenByteTableError::TokenIdOutsideTable {
                        token_id,
                        entry_count: self.entries.len(),
                    })
            })
    }

    #[must_use]
    pub fn vocabulary_token_ids(&self) -> AllowedTokenIdSet {
        AllowedTokenIdSet {
            bit_words: self
                .entries
                .chunks(32)
                .map(|token_bytes_chunk| {
                    token_bytes_chunk
                        .iter()
                        .rev()
                        .fold(0_u32, |bit_word, token_bytes| {
                            (bit_word << 1)
                                | u32::from(!matches!(token_bytes, TokenBytes::Unassigned))
                        })
                })
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use mist_tokenizer_json::tokenizer_json::TokenizerJson;

    use super::TokenByteTable;
    use crate::token_byte_table_error::TokenByteTableError;
    use crate::token_bytes::TokenBytes;

    fn fixture_tokenizer_json(file_name: &str) -> TokenizerJson {
        TokenizerJson::read(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures")
                .join(file_name),
        )
        .unwrap()
    }

    #[test]
    fn tokenizer_without_added_tokens_is_rejected() {
        assert!(matches!(
            TokenByteTable::new(
                &fixture_tokenizer_json("tokenizer_without_added_tokens.json"),
                1
            ),
            Err(TokenByteTableError::AddedTokensUnparsable { .. })
        ));
    }

    #[test]
    fn tokenizer_that_is_not_byte_level_is_rejected() {
        assert!(matches!(
            TokenByteTable::new(
                &fixture_tokenizer_json("tokenizer_with_word_piece_decoder.json"),
                1
            ),
            Err(TokenByteTableError::TokenBytesNotExtractable { .. })
        ));
    }

    #[test]
    fn token_id_outside_the_table_is_rejected() {
        assert!(matches!(
            TokenByteTable {
                entries: vec![TokenBytes::Unassigned],
            }
            .token_bytes(1),
            Err(TokenByteTableError::TokenIdOutsideTable {
                token_id: 1,
                entry_count: 1
            })
        ));
    }

    #[test]
    fn lowest_vocabulary_token_id_skips_unassigned_entries() {
        assert_eq!(
            TokenByteTable {
                entries: vec![
                    TokenBytes::Unassigned,
                    TokenBytes::Control {
                        content: "<".to_owned(),
                    },
                    TokenBytes::text(vec![97]),
                ],
            }
            .lowest_vocabulary_token_id(),
            Some(1)
        );
    }

    #[test]
    fn vocabulary_token_ids_leave_out_unassigned_entries() {
        let vocabulary_token_ids = TokenByteTable {
            entries: vec![
                TokenBytes::text(vec![97]),
                TokenBytes::Unassigned,
                TokenBytes::Control {
                    content: "<".to_owned(),
                },
            ],
        }
        .vocabulary_token_ids();

        assert_eq!(
            [0, 1, 2, 3].map(|token_id| vocabulary_token_ids.contains(token_id)),
            [true, false, true, false]
        );
    }
}
