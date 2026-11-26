use std::path::Path;

use tokenizers::AddedToken;
use tokenizers::NormalizedString;
use tokenizers::Normalizer;
use tokenizers::Tokenizer;

use crate::tokenizer_error::TokenizerError;

#[derive(Clone, Debug)]
pub struct ModelTokenizer {
    tokenizer: Tokenizer,
}

impl ModelTokenizer {
    /// # Errors
    ///
    /// Returns [`TokenizerError::TokenizerUnloadable`] when the file is not a tokenizer definition.
    pub fn open(path: &Path) -> Result<Self, TokenizerError> {
        Tokenizer::from_file(path)
            .map(|tokenizer| Self { tokenizer })
            .map_err(|source| TokenizerError::TokenizerUnloadable {
                path: path.display().to_string(),
                source,
            })
    }

    /// # Errors
    ///
    /// Returns [`TokenizerError::TokenIdNotInVocabulary`] when an id is not in the vocabulary.
    pub fn decode(&self, token_ids: &[u32]) -> Result<String, TokenizerError> {
        token_ids
            .iter()
            .find(|token_id| self.tokenizer.id_to_token(**token_id).is_none())
            .map_or_else(
                || {
                    self.tokenizer
                        .decode(token_ids, false)
                        .map_err(TokenizerError::DecodeFailed)
                },
                |token_id| Err(TokenizerError::TokenIdNotInVocabulary { id: *token_id }),
            )
    }

    /// # Errors
    ///
    /// Returns [`TokenizerError::AddedTokenInText`] when the text spells an added token of the vocabulary, [`TokenizerError::TextNotRepresentable`] when tokens cannot represent all of its characters, or the [`TokenizerError`] of text that cannot be normalized, tokenized or decoded.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let added_tokens = self
            .tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder();

        self.tokenizer
            .encode(text, false)
            .map_err(TokenizerError::EncodeFailed)
            .and_then(|encoding| {
                encoding
                    .get_ids()
                    .iter()
                    .find_map(|token_id| {
                        added_tokens
                            .get(token_id)
                            .map(
                                |AddedToken { content, .. }| TokenizerError::AddedTokenInText {
                                    token_id: *token_id,
                                    token_text: content.clone(),
                                },
                            )
                    })
                    .map_or_else(|| Ok(encoding.get_ids().to_vec()), Err)
            })
            .and_then(|token_ids| {
                self.normalized_text(text).and_then(|normalized_text| {
                    self.tokenizer
                        .decode(&token_ids, false)
                        .map_err(TokenizerError::DecodeFailed)
                        .and_then(|decoded_text| {
                            if decoded_text == normalized_text {
                                Ok(token_ids)
                            } else {
                                Err(TokenizerError::TextNotRepresentable {
                                    text: text.to_owned(),
                                })
                            }
                        })
                })
            })
    }

    /// # Errors
    ///
    /// Returns [`TokenizerError::TokenStringNotInVocabulary`] when the token is not exactly one vocabulary entry.
    pub fn token_id(&self, token: &str) -> Result<u32, TokenizerError> {
        self.tokenizer.token_to_id(token).ok_or_else(|| {
            TokenizerError::TokenStringNotInVocabulary {
                token: token.to_owned(),
            }
        })
    }

    fn normalized_text(&self, text: &str) -> Result<String, TokenizerError> {
        self.tokenizer
            .get_normalizer()
            .map_or_else(
                || Ok(text.to_owned()),
                |normalizer| {
                    let mut normalized_string = NormalizedString::from(text);

                    normalizer
                        .normalize(&mut normalized_string)
                        .map(|()| normalized_string.get().to_owned())
                },
            )
            .map_err(TokenizerError::TextNormalizationFailed)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use mist_token_byte_table_tests::tiny_tokenizer_path::tiny_tokenizer_path;

    use super::ModelTokenizer;
    use crate::tokenizer_error::TokenizerError;

    #[test]
    fn missing_tokenizer_file_is_unloadable() {
        assert!(matches!(
            ModelTokenizer::open(Path::new("/nonexistent/tokenizer.json")),
            Err(TokenizerError::TokenizerUnloadable { .. })
        ));
    }

    #[test]
    fn text_the_vocabulary_cannot_represent_is_rejected() {
        assert!(matches!(
            ModelTokenizer::open(&tiny_tokenizer_path())
                .unwrap()
                .encode("a<b"),
            Err(TokenizerError::TextNotRepresentable { text }) if text == "a<b"
        ));
    }
}
