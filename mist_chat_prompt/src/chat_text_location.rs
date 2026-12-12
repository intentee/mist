use std::fmt;

/// Identifies the request message or tool field that produced a text segment in a chat prompt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatTextLocation {
    MessageContent {
        message_index: usize,
    },
    MessageReasoningContent {
        message_index: usize,
    },
    ToolCallFunctionArguments {
        message_index: usize,
        tool_call_index: usize,
    },
    ToolCallFunctionName {
        message_index: usize,
        tool_call_index: usize,
    },
    ToolDeclaration {
        tool_index: usize,
    },
    Unattributed,
}

impl ChatTextLocation {
    /// Returns the `OpenAI` API `error.param` field path for attributed locations.
    #[must_use]
    pub fn request_param(self) -> Option<String> {
        match self {
            Self::Unattributed => None,
            Self::MessageContent { .. }
            | Self::MessageReasoningContent { .. }
            | Self::ToolCallFunctionArguments { .. }
            | Self::ToolCallFunctionName { .. }
            | Self::ToolDeclaration { .. } => Some(self.to_string()),
        }
    }
}

impl fmt::Display for ChatTextLocation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::MessageContent { message_index } => {
                write!(formatter, "messages[{message_index}].content")
            }
            Self::MessageReasoningContent { message_index } => {
                write!(formatter, "messages[{message_index}].reasoning_content")
            }
            Self::ToolCallFunctionArguments {
                message_index,
                tool_call_index,
            } => write!(
                formatter,
                "messages[{message_index}].tool_calls[{tool_call_index}].function.arguments"
            ),
            Self::ToolCallFunctionName {
                message_index,
                tool_call_index,
            } => write!(
                formatter,
                "messages[{message_index}].tool_calls[{tool_call_index}].function.name"
            ),
            Self::ToolDeclaration { tool_index } => write!(formatter, "tools[{tool_index}]"),
            Self::Unattributed => formatter.write_str("prompt"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ChatTextLocation;

    #[test]
    fn every_location_formats_its_request_param_path() {
        assert_eq!(
            ChatTextLocation::MessageContent { message_index: 2 }.request_param(),
            Some("messages[2].content".to_owned())
        );
        assert_eq!(
            ChatTextLocation::MessageReasoningContent { message_index: 1 }.request_param(),
            Some("messages[1].reasoning_content".to_owned())
        );
        assert_eq!(
            ChatTextLocation::ToolCallFunctionArguments {
                message_index: 1,
                tool_call_index: 0,
            }
            .request_param(),
            Some("messages[1].tool_calls[0].function.arguments".to_owned())
        );
        assert_eq!(
            ChatTextLocation::ToolCallFunctionName {
                message_index: 1,
                tool_call_index: 2,
            }
            .request_param(),
            Some("messages[1].tool_calls[2].function.name".to_owned())
        );
        assert_eq!(
            ChatTextLocation::ToolDeclaration { tool_index: 3 }.request_param(),
            Some("tools[3]".to_owned())
        );
        assert_eq!(ChatTextLocation::Unattributed.request_param(), None);
        assert_eq!(ChatTextLocation::Unattributed.to_string(), "prompt");
    }
}
