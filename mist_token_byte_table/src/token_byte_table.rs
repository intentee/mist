use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use llguidance::token_bytes_from_tokenizer_json;
use serde::Deserialize;
use serde_json::Value;

use mist_token_constraint::allowed_token_id_set::AllowedTokenIdSet;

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
    /// Returns the [`TokenByteTableError`] of a tokenizer file that cannot be read as byte-level tokens fitting the model's logits.
    pub fn from_tokenizer_file(
        tokenizer_path: &Path,
        logit_count: usize,
    ) -> Result<Self, TokenByteTableError> {
        let tokenizer_json = fs::read(tokenizer_path)
            .map_err(|source| TokenByteTableError::TokenizerFileUnreadable {
                tokenizer_path: tokenizer_path.to_path_buf(),
                source,
            })
            .and_then(|tokenizer_bytes| {
                serde_json::from_slice::<Value>(&tokenizer_bytes).map_err(|source| {
                    TokenByteTableError::TokenizerFileUnparsable {
                        tokenizer_path: tokenizer_path.to_path_buf(),
                        source,
                    }
                })
            })?;
        let TokenizerAddedTokens { added_tokens } =
            TokenizerAddedTokens::deserialize(&tokenizer_json).map_err(|source| {
                TokenByteTableError::AddedTokensUnparsable {
                    tokenizer_path: tokenizer_path.to_path_buf(),
                    source,
                }
            })?;
        let vocabulary_token_bytes =
            token_bytes_from_tokenizer_json(&tokenizer_json).map_err(|source| {
                TokenByteTableError::TokenBytesNotExtractable {
                    tokenizer_path: tokenizer_path.to_path_buf(),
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
                                TokenBytes::Text { bytes }
                            }
                        },
                        |content| TokenBytes::Control {
                            bytes: content.as_bytes().to_vec(),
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
    use std::path::PathBuf;

    use mist_huggingface_cache_lookup_tests::cached_qwen3_5_0_8b_file_path::cached_qwen3_5_0_8b_file_path;
    use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;

    use super::TokenByteTable;
    use crate::token_byte_table_error::TokenByteTableError;
    use crate::token_bytes::TokenBytes;

    fn fixture_path(file_name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join(file_name)
    }

    #[test]
    fn added_tokens_are_control_tokens_and_padding_is_unassigned() {
        let TokenByteTable { entries } = TokenByteTable::from_tokenizer_file(
            &cached_qwen3_5_0_8b_file_path(CheckpointFileRole::Tokenizer).unwrap(),
            248_320,
        )
        .unwrap();

        assert_eq!(
            [248_045_usize, 248_068, 248_319].map(|token_id| entries.get(token_id).cloned()),
            [
                Some(TokenBytes::Control {
                    bytes: b"<|im_start|>".to_vec()
                }),
                Some(TokenBytes::Control {
                    bytes: b"<think>".to_vec()
                }),
                Some(TokenBytes::Unassigned),
            ]
        );
    }

    #[test]
    fn byte_level_tokens_are_text_with_their_bytes() {
        let TokenByteTable { entries } = TokenByteTable::from_tokenizer_file(
            &cached_qwen3_5_0_8b_file_path(CheckpointFileRole::Tokenizer).unwrap(),
            248_320,
        )
        .unwrap();

        assert_eq!(
            entries.get(198).cloned(),
            Some(TokenBytes::Text {
                bytes: b"\n".to_vec()
            })
        );
    }

    #[test]
    fn tokenizer_with_more_tokens_than_logits_is_rejected() {
        assert!(matches!(
            TokenByteTable::from_tokenizer_file(
                &cached_qwen3_5_0_8b_file_path(CheckpointFileRole::Tokenizer).unwrap(),
                10
            ),
            Err(TokenByteTableError::VocabularyExceedsLogitCount {
                logit_count: 10,
                ..
            })
        ));
    }

    #[test]
    fn missing_tokenizer_file_is_unreadable() {
        assert!(matches!(
            TokenByteTable::from_tokenizer_file(&fixture_path("absent.json"), 1),
            Err(TokenByteTableError::TokenizerFileUnreadable { .. })
        ));
    }

    #[test]
    fn tokenizer_file_that_is_not_json_is_unparsable() {
        assert!(matches!(
            TokenByteTable::from_tokenizer_file(
                &Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
                1
            ),
            Err(TokenByteTableError::TokenizerFileUnparsable { .. })
        ));
    }

    #[test]
    fn tokenizer_without_added_tokens_is_rejected() {
        assert!(matches!(
            TokenByteTable::from_tokenizer_file(
                &fixture_path("tokenizer_without_added_tokens.json"),
                1
            ),
            Err(TokenByteTableError::AddedTokensUnparsable { .. })
        ));
    }

    #[test]
    fn tokenizer_that_is_not_byte_level_is_rejected() {
        assert!(matches!(
            TokenByteTable::from_tokenizer_file(
                &fixture_path("tokenizer_with_word_piece_decoder.json"),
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
                    TokenBytes::Control { bytes: vec![60] },
                    TokenBytes::Text { bytes: vec![97] },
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
                TokenBytes::Text { bytes: vec![97] },
                TokenBytes::Unassigned,
                TokenBytes::Control { bytes: vec![60] },
            ],
        }
        .vocabulary_token_ids();

        assert_eq!(
            [0, 1, 2, 3].map(|token_id| vocabulary_token_ids.contains(token_id)),
            [true, false, true, false]
        );
    }
}
