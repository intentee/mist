use std::error::Error as StdError;
use std::path::PathBuf;

use thiserror::Error;

use mist_tokenizer_json_file::tokenizer_json_error::TokenizerJsonError;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error(
        "the text contains {token_text} (token id {token_id}), an added token that text may not produce"
    )]
    AddedTokenInText { token_id: u32, token_text: String },
    #[error("the token ids cannot be decoded")]
    DecodeFailed(#[source] Box<dyn StdError + Send + Sync>),
    #[error("the text cannot be encoded")]
    EncodeFailed(#[source] Box<dyn StdError + Send + Sync>),
    #[error("the text cannot be normalized by the tokenizer")]
    TextNormalizationFailed(#[source] Box<dyn StdError + Send + Sync>),
    #[error("the text {text:?} has characters that no token of the vocabulary represents")]
    TextNotRepresentable { text: String },
    #[error("the token id {id} is not in the vocabulary")]
    TokenIdNotInVocabulary { id: u32 },
    #[error("{token} is not one token of the vocabulary")]
    TokenStringNotInVocabulary { token: String },
    #[error("the tokenizer file cannot be read")]
    TokenizerJsonNotRead(#[source] TokenizerJsonError),
    #[error("the tokenizer {} is not a tokenizer definition", tokenizer_path.display())]
    TokenizerNotDeserializable {
        tokenizer_path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
}
