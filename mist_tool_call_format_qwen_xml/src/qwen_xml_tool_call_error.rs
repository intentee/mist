use std::string::FromUtf8Error;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum QwenXmlToolCallError {
    #[error("the grammar capture name {name} is not one of the tool call format")]
    UnknownCaptureName { name: String },
    #[error("a JSON parameter value of a tool call cannot be parsed")]
    ParameterJsonNotParsable(#[source] serde_json::Error),
    #[error("a text parameter value of a tool call is not UTF-8")]
    ParameterTextNotUtf8(#[source] FromUtf8Error),
}
