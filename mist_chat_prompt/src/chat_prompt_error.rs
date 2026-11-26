use thiserror::Error;

use mist_tokenizer::tokenizer_error::TokenizerError;

use crate::chat_marker::ChatMarker;

#[derive(Debug, Error)]
pub enum ChatPromptError {
    #[error("the chat marker {marker:?} is not one token of the vocabulary")]
    MarkerNotInVocabulary { marker: ChatMarker },
    #[error("a text segment of the chat prompt cannot be tokenized")]
    TextNotTokenizable(#[source] TokenizerError),
}
