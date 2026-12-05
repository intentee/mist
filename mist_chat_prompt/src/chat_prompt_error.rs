use std::sync::Arc;

use thiserror::Error;

use mist_tokenizer::tokenizer_error::TokenizerError;

use crate::chat_marker::ChatMarker;

#[derive(Debug, Error)]
pub enum ChatPromptError {
    #[error("the fixed text {fixed_text:?} is not among the fixed texts encoded at startup")]
    FixedTextNotEncodedAtStartup { fixed_text: &'static str },
    #[error("a fixed text of the chat template cannot be tokenized")]
    FixedTextNotTokenizable(#[source] Arc<TokenizerError>),
    #[error("the chat marker {marker:?} is not one token of the vocabulary")]
    MarkerNotInVocabulary { marker: ChatMarker },
    #[error("a text segment of the chat prompt cannot be tokenized")]
    TextNotTokenizable(#[source] TokenizerError),
}
