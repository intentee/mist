use std::error::Error as StdError;
use std::io;
use std::num::TryFromIntError;
use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum TokenByteTableError {
    #[error("the added tokens of the tokenizer {} are not added-token entries", tokenizer_path.display())]
    AddedTokensUnparsable {
        tokenizer_path: PathBuf,
        #[source]
        source: serde_json::Error,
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
    #[error("the tokenizer {} is not a JSON document", tokenizer_path.display())]
    TokenizerFileUnparsable {
        tokenizer_path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("the tokenizer {} cannot be read", tokenizer_path.display())]
    TokenizerFileUnreadable {
        tokenizer_path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error(
        "the tokenizer has {vocabulary_size} tokens, more than the {logit_count} logits of the model"
    )]
    VocabularyExceedsLogitCount {
        vocabulary_size: usize,
        logit_count: usize,
    },
}
