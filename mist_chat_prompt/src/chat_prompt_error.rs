use thiserror::Error;

use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum ChatPromptError {
    #[error("a chat marker is not one token of the vocabulary")]
    MarkerNotInVocabulary(#[source] TokenizerError),
    #[error("a text segment of the chat prompt cannot be tokenized")]
    TextNotTokenizable(#[source] TokenizerError),
}
