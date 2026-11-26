use std::collections::BTreeSet;

use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::openjev_error::OpenJevError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OpenJevLabel {
    pub letter: char,
    pub token_id: u32,
}

impl OpenJevLabel {
    /// # Errors
    ///
    /// Returns the [`OpenJevError`] of a letter that does not encode to exactly one token, or of two letters that encode to the same token.
    pub fn every_label(tokenizer: &ModelTokenizer) -> Result<Vec<Self>, OpenJevError> {
        let mut token_ids = BTreeSet::new();

        ('A'..='Z')
            .chain('a'..='z')
            .map(|letter| {
                tokenizer
                    .encode(&letter.to_string())
                    .map_err(|source| OpenJevError::LabelNotEncodable { letter, source })
                    .and_then(|encoded| match encoded.as_slice() {
                        [token_id] => Ok(Self {
                            letter,
                            token_id: *token_id,
                        }),
                        _ => Err(OpenJevError::LabelNotSingleToken {
                            letter,
                            token_ids: encoded,
                        }),
                    })
                    .and_then(|label| {
                        if token_ids.insert(label.token_id) {
                            Ok(label)
                        } else {
                            Err(OpenJevError::LabelTokenIdDuplicated {
                                letter,
                                token_id: label.token_id,
                            })
                        }
                    })
            })
            .collect()
    }
}
