use std::error::Error as StdError;
use std::num::TryFromIntError;
use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum TokenByteTableError {
    #[error(
        "added token {token_id} is {added_token:?}, but the vocabulary declares that id as {model_vocabulary_token:?}"
    )]
    AddedTokenContradictsModelVocabularyToken {
        token_id: usize,
        added_token: String,
        model_vocabulary_token: String,
    },
    #[error("the added tokens of the tokenizer {} are not added-token entries", tokenizer_path.display())]
    AddedTokensUnparsable {
        tokenizer_path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error(
        "the vocabulary declares token id {token_id} for both {first_token:?} and {second_token:?}"
    )]
    TokenIdOfTwoModelVocabularyTokens {
        token_id: usize,
        first_token: String,
        second_token: String,
    },
    #[error("the token id does not fit in a memory-sized index")]
    TokenIdExceedsUsize(#[source] TryFromIntError),
    #[error("the token id {token_id} is outside the {entry_count} entries of the token byte table")]
    TokenIdOutsideTable { token_id: u32, entry_count: usize },
    #[error("the token bytes cannot be extracted from the tokenizer {}", tokenizer_path.display())]
    TokenBytesNotExtractable {
        tokenizer_path: PathBuf,
        #[source]
        source: Box<dyn StdError + Send + Sync>,
    },
    #[error("vocabulary token {token_id} has no bytes")]
    ModelVocabularyTokenEmpty { token_id: usize },
    #[error("the model vocabulary of the tokenizer {} is not a map of tokens to ids", tokenizer_path.display())]
    ModelVocabularyUnparsable {
        tokenizer_path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error(
        "the tokenizer has {vocabulary_size} tokens, more than the {logit_count} logits of the model"
    )]
    VocabularyExceedsLogitCount {
        vocabulary_size: usize,
        logit_count: usize,
    },
}
