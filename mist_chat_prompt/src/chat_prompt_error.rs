use std::sync::Arc;

use thiserror::Error;

use mist_tokenizer::tokenizer_error::TokenizerError;

use crate::chat_marker::ChatMarker;
use crate::chat_text_location::ChatTextLocation;

#[derive(Debug, Error)]
pub enum ChatPromptError {
    #[error("the fixed text {fixed_text:?} is not among the fixed texts encoded at startup")]
    FixedTextNotEncodedAtStartup { fixed_text: &'static str },
    #[error("a fixed text of the chat template cannot be tokenized")]
    FixedTextNotTokenizable(#[source] Arc<TokenizerError>),
    #[error("the chat marker {marker:?} is not one token of the vocabulary")]
    MarkerNotInVocabulary { marker: ChatMarker },
    #[error("text at {location} cannot be tokenized")]
    TextNotTokenizable {
        location: ChatTextLocation,
        #[source]
        source: TokenizerError,
    },
}
