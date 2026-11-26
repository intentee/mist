use std::error::Error as StdError;
use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum LlguidanceTokenConstraintError {
    #[error("computing the tokens the grammar allows failed")]
    AllowedTokenIdsComputationFailed(#[source] Box<dyn StdError + Send + Sync>),
    #[error(
        "the end-of-generation token id {token_id} is outside the {vocabulary_size} tokens of the vocabulary"
    )]
    EndOfGenerationTokenIdOutsideVocabulary { token_id: u32, vocabulary_size: u32 },
    #[error("the JSON Schema cannot be compiled into a grammar")]
    JsonSchemaNotCompilable(#[source] Box<dyn StdError + Send + Sync>),
    #[error("the Lark grammar cannot be compiled")]
    LarkGrammarNotCompilable(#[source] Box<dyn StdError + Send + Sync>),
    #[error("the constrained generation needs at least one end-of-generation token id")]
    NoEndOfGenerationTokenId,
    #[error("the grammar parser factory cannot be created for the vocabulary")]
    ParserFactoryNotCreatable(#[source] Box<dyn StdError + Send + Sync>),
    #[error("the regular expression cannot be compiled into a grammar")]
    RegularExpressionNotCompilable(#[source] Box<dyn StdError + Send + Sync>),
    #[error("the grammar rejected the token {token_id}")]
    TokenIdRejected {
        token_id: u32,
        #[source]
        source: Box<dyn StdError + Send + Sync>,
    },
    #[error("the vocabulary has more entries than 32-bit token ids")]
    VocabularyExceedsU32(#[source] TryFromIntError),
}
