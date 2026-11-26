use std::collections::HashMap;

use crate::model_tokenizer::ModelTokenizer;
use crate::tokenizer_error::TokenizerError;

pub struct MemoizingTokenizer<'tokenizer> {
    tokenizer: &'tokenizer ModelTokenizer,
    encoded_texts: HashMap<String, Vec<u32>>,
}

impl<'tokenizer> MemoizingTokenizer<'tokenizer> {
    #[must_use]
    pub fn new(tokenizer: &'tokenizer ModelTokenizer) -> Self {
        Self {
            tokenizer,
            encoded_texts: HashMap::new(),
        }
    }

    /// # Errors
    ///
    /// Returns the [`TokenizerError`] of a text the tokenizer cannot encode.
    pub fn encode(&mut self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        match self.encoded_texts.get(text) {
            Some(token_ids) => Ok(token_ids.clone()),
            None => self.tokenizer.encode(text).inspect(|token_ids| {
                self.encoded_texts
                    .insert(text.to_owned(), token_ids.clone());
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_token_byte_table_tests::tiny_tokenizer_path::tiny_tokenizer_path;
    use mist_tokenizer_json::tokenizer_json::TokenizerJson;

    use super::MemoizingTokenizer;
    use crate::model_tokenizer::ModelTokenizer;

    #[test]
    fn memoized_encoding_of_repeated_text_matches_the_tokenizer() {
        let tokenizer =
            ModelTokenizer::new(&TokenizerJson::read(&tiny_tokenizer_path()).unwrap()).unwrap();
        let mut memoizing_tokenizer = MemoizingTokenizer::new(&tokenizer);
        let expected = tokenizer.encode("ab").unwrap();

        assert_eq!(
            [
                memoizing_tokenizer.encode("ab").unwrap(),
                memoizing_tokenizer.encode("ab").unwrap()
            ],
            [expected.clone(), expected]
        );
    }
}
