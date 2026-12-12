use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::btree_map::Entry;
use std::iter;

use llguidance::token_bytes_from_tokenizer_json;
use serde::Deserialize;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_tokenizer_json_file::tokenizer_json::TokenizerJson;

use crate::added_token::AddedToken;
use crate::token_byte_table_error::TokenByteTableError;
use crate::token_bytes::TokenBytes;
use crate::tokenizer_json_added_tokens::TokenizerJsonAddedTokens;
use crate::tokenizer_json_model::TokenizerJsonModel;
use crate::tokenizer_json_model_vocabulary::TokenizerJsonModelVocabulary;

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
        let TokenizerJsonAddedTokens { added_tokens } =
            TokenizerJsonAddedTokens::deserialize(value).map_err(|source| {
                TokenByteTableError::AddedTokensUnparsable {
                    tokenizer_path: tokenizer_path.clone(),
                    source,
                }
            })?;
        let TokenizerJsonModelVocabulary {
            model: TokenizerJsonModel { vocab },
        } = TokenizerJsonModelVocabulary::deserialize(value).map_err(|source| {
            TokenByteTableError::ModelVocabularyUnparsable {
                tokenizer_path: tokenizer_path.clone(),
                source,
            }
        })?;
        let vocabulary_tokens = Self::model_vocabulary_tokens_by_id(vocab)?;
        let control_token_contents =
            Self::control_token_contents(added_tokens, &vocabulary_tokens)?;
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

        vocabulary_token_bytes
            .into_iter()
            .chain(iter::repeat_with(Vec::new))
            .take(logit_count)
            .enumerate()
            .map(|(token_id, bytes)| {
                control_token_contents.get(&token_id).map_or_else(
                    || {
                        if !vocabulary_tokens.contains_key(&token_id) {
                            Ok(TokenBytes::Unassigned)
                        } else if bytes.is_empty() {
                            Err(TokenByteTableError::ModelVocabularyTokenEmpty { token_id })
                        } else {
                            Ok(TokenBytes::text(bytes))
                        }
                    },
                    |content| {
                        Ok(TokenBytes::Control {
                            content: content.clone(),
                        })
                    },
                )
            })
            .collect::<Result<Vec<TokenBytes>, TokenByteTableError>>()
            .map(|entries| Self { entries })
    }

    #[must_use]
    pub fn control_token_ids(&self) -> BTreeSet<u32> {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(token_id, token_bytes)| match token_bytes {
                TokenBytes::Control { .. } => u32::try_from(token_id).ok(),
                TokenBytes::Text { .. } | TokenBytes::Unassigned => None,
            })
            .collect()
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
                .chunks(u32::BITS as usize)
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

    fn control_token_contents(
        added_tokens: Vec<AddedToken>,
        vocabulary_tokens: &BTreeMap<usize, String>,
    ) -> Result<BTreeMap<usize, String>, TokenByteTableError> {
        added_tokens
            .into_iter()
            .map(
                |AddedToken { id, content }| match vocabulary_tokens.get(&id) {
                    Some(model_vocabulary_token) if *model_vocabulary_token != content => Err(
                        TokenByteTableError::AddedTokenContradictsModelVocabularyToken {
                            token_id: id,
                            added_token: content,
                            model_vocabulary_token: model_vocabulary_token.clone(),
                        },
                    ),
                    Some(_) | None => Ok((id, content)),
                },
            )
            .collect()
    }

    fn model_vocabulary_tokens_by_id(
        vocab: BTreeMap<String, usize>,
    ) -> Result<BTreeMap<usize, String>, TokenByteTableError> {
        vocab.into_iter().try_fold(
            BTreeMap::new(),
            |mut vocabulary_tokens, (token, token_id)| match vocabulary_tokens.entry(token_id) {
                Entry::Vacant(vacant_entry) => {
                    vacant_entry.insert(token);

                    Ok(vocabulary_tokens)
                }
                Entry::Occupied(occupied_entry) => {
                    Err(TokenByteTableError::TokenIdOfTwoModelVocabularyTokens {
                        token_id,
                        first_token: occupied_entry.get().clone(),
                        second_token: token,
                    })
                }
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::Path;

    use mist_tokenizer_json_file::tokenizer_json::TokenizerJson;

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
    fn model_vocabulary_that_is_not_a_token_map_is_rejected() {
        assert!(matches!(
            TokenByteTable::new(
                &fixture_tokenizer_json("tokenizer_with_vocabulary_list.json"),
                1
            ),
            Err(TokenByteTableError::ModelVocabularyUnparsable { .. })
        ));
    }

    #[test]
    fn token_id_of_two_model_vocabulary_tokens_is_rejected() {
        assert!(matches!(
            TokenByteTable::new(
                &fixture_tokenizer_json("tokenizer_with_two_vocabulary_tokens_of_one_id.json"),
                1
            ),
            Err(TokenByteTableError::TokenIdOfTwoModelVocabularyTokens {
                token_id: 0,
                first_token,
                second_token,
            }) if [first_token.as_str(), second_token.as_str()] == ["a", "b"]
        ));
    }

    #[test]
    fn added_token_contradicting_its_model_vocabulary_token_is_rejected() {
        assert!(matches!(
            TokenByteTable::new(
                &fixture_tokenizer_json(
                    "tokenizer_with_added_token_contradicting_its_vocabulary_token.json"
                ),
                1
            ),
            Err(TokenByteTableError::AddedTokenContradictsModelVocabularyToken {
                token_id: 0,
                added_token,
                model_vocabulary_token,
            }) if [added_token.as_str(), model_vocabulary_token.as_str()] == ["<x>", "a"]
        ));
    }

    #[test]
    fn empty_model_vocabulary_token_is_rejected() {
        assert!(matches!(
            TokenByteTable::new(
                &fixture_tokenizer_json("tokenizer_with_empty_vocabulary_token.json"),
                1
            ),
            Err(TokenByteTableError::ModelVocabularyTokenEmpty { token_id: 0 })
        ));
    }

    #[test]
    fn token_ids_the_tokenizer_does_not_declare_are_unassigned() {
        assert_eq!(
            TokenByteTable::new(
                &fixture_tokenizer_json("tokenizer_with_undeclared_token_ids.json"),
                4
            )
            .map(|TokenByteTable { entries }| entries)
            .ok(),
            Some(vec![
                TokenBytes::text(b"a".to_vec()),
                TokenBytes::Unassigned,
                TokenBytes::Control {
                    content: "<c>".to_owned(),
                },
                TokenBytes::Unassigned,
            ])
        );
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

    #[test]
    fn control_token_ids_include_only_control_entries() {
        let control_token_ids = TokenByteTable {
            entries: vec![
                TokenBytes::text(vec![97]),
                TokenBytes::Unassigned,
                TokenBytes::Control {
                    content: "<c>".to_owned(),
                },
            ],
        }
        .control_token_ids();

        assert_eq!(control_token_ids, BTreeSet::from([2]));
    }
}
