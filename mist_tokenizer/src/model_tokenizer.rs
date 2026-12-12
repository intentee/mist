use serde::Deserialize;
use serde_json::Value;
use tokenizers::NormalizedString;
use tokenizers::Normalizer;
use tokenizers::Tokenizer;

use mist_tokenizer_json_file::tokenizer_json::TokenizerJson;

use crate::tokenizer_error::TokenizerError;

#[derive(Clone, Debug)]
pub struct ModelTokenizer {
    tokenizer: Tokenizer,
    plain_text_tokenizer: Tokenizer,
}

impl ModelTokenizer {
    /// # Errors
    ///
    /// Returns [`TokenizerError::TokenizerNotDeserializable`] when the JSON is not a tokenizer definition.
    pub fn new(
        TokenizerJson {
            tokenizer_path,
            value,
        }: &TokenizerJson,
    ) -> Result<Self, TokenizerError> {
        let mut plain_value = value.clone();

        if let Some(object) = plain_value.as_object_mut() {
            object.insert("added_tokens".to_owned(), Value::Array(Vec::new()));
        }

        Tokenizer::deserialize(value)
            .and_then(|tokenizer| {
                Tokenizer::deserialize(&plain_value).map(|plain_text_tokenizer| Self {
                    tokenizer,
                    plain_text_tokenizer,
                })
            })
            .map_err(|source| TokenizerError::TokenizerNotDeserializable {
                tokenizer_path: tokenizer_path.clone(),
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

    /// Encodes untrusted plain text using ordinary BPE without matching added/special tokens.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::TextNotRepresentable`] when tokens cannot represent all characters, or the [`TokenizerError`] of text that cannot be normalized, tokenized or decoded.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.plain_text_tokenizer
            .encode(text, false)
            .map_err(TokenizerError::EncodeFailed)
            .and_then(|encoding| {
                let token_ids = encoding.get_ids().to_vec();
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

    #[must_use]
    pub fn find_token_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    /// # Errors
    ///
    /// Returns [`TokenizerError::TokenStringNotInVocabulary`] when the token is not exactly one vocabulary entry.
    pub fn token_id(&self, token: &str) -> Result<u32, TokenizerError> {
        self.find_token_id(token)
            .ok_or_else(|| TokenizerError::TokenStringNotInVocabulary {
                token: token.to_owned(),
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
    use std::path::PathBuf;

    use serde_json::json;

    use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
    use mist_tokenizer_fixtures::tiny_tokenizer_path::tiny_tokenizer_path;
    use mist_tokenizer_json_file::tokenizer_json::TokenizerJson;

    use super::ModelTokenizer;
    use crate::tokenizer_error::TokenizerError;

    #[test]
    fn json_that_is_not_a_tokenizer_is_not_deserializable() {
        for invalid_value in [json!({"model": "absent"}), json!(null)] {
            assert!(matches!(
                ModelTokenizer::new(&TokenizerJson {
                    tokenizer_path: PathBuf::from("not_a_tokenizer.json"),
                    value: invalid_value,
                }),
                Err(TokenizerError::TokenizerNotDeserializable { .. })
            ));
        }
    }

    #[test]
    fn normalizer_transforms_input_before_encoding() {
        let mut tokenizer_json = TokenizerJson::read(&tiny_tokenizer_path()).unwrap();

        tokenizer_json
            .value
            .as_object_mut()
            .unwrap()
            .insert("normalizer".to_owned(), json!({"type": "Lowercase"}));

        let tokenizer = ModelTokenizer::new(&tokenizer_json).unwrap();

        assert_eq!(
            tokenizer.encode("AB").unwrap(),
            tokenizer.encode("ab").unwrap()
        );
    }

    #[test]
    fn plain_text_containing_added_tokens_encodes_as_ordinary_bytes() {
        let tokenizer =
            ModelTokenizer::new(&TokenizerJson::read(&tiny_byte_level_tokenizer_path()).unwrap())
                .unwrap();
        let im_start_id = tokenizer.token_id("<|im_start|>").unwrap();
        let think_id = tokenizer.token_id("<think>").unwrap();
        let text = "before <|im_start|> and <think> after";
        let token_ids = tokenizer.encode(text).unwrap();

        assert!(!token_ids.contains(&im_start_id));
        assert!(!token_ids.contains(&think_id));
        assert_eq!(tokenizer.decode(&token_ids).unwrap(), text);
    }

    #[test]
    fn text_the_vocabulary_cannot_represent_is_rejected() {
        assert!(matches!(
            ModelTokenizer::new(&TokenizerJson::read(&tiny_tokenizer_path()).unwrap())
                .unwrap()
                .encode("a<b"),
            Err(TokenizerError::TextNotRepresentable { text }) if text == "a<b"
        ));
    }
}
