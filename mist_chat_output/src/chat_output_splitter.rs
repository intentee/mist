use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_incremental_text_decoder::decoded_token::DecodedToken;

use crate::chat_output_error::ChatOutputError;
use crate::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use crate::chat_output_piece::ChatOutputPiece;
use crate::chat_output_section::ChatOutputSection;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChatOutputSplitter {
    pub section: ChatOutputSection,
    pub marker_token_ids: ChatOutputMarkerTokenIds,
}

impl ChatOutputSplitter {
    #[must_use]
    pub const fn new(
        thinking_mode: ThinkingMode,
        marker_token_ids: ChatOutputMarkerTokenIds,
    ) -> Self {
        Self {
            section: match thinking_mode {
                ThinkingMode::Disabled => ChatOutputSection::Content,
                ThinkingMode::Enabled(_) => ChatOutputSection::Reasoning,
            },
            marker_token_ids,
        }
    }

    /// # Errors
    ///
    /// Returns the [`ChatOutputError`] of a control token the chat format does not place in the current section.
    pub fn push(
        &mut self,
        decoded_token: DecodedToken,
    ) -> Result<ChatOutputPiece, ChatOutputError> {
        let ChatOutputMarkerTokenIds {
            think_end,
            tool_call_start,
            tool_call_end,
        } = self.marker_token_ids;

        match self.section {
            ChatOutputSection::Content => match decoded_token {
                DecodedToken::Control { token_id } if token_id == tool_call_start => {
                    self.section = ChatOutputSection::ToolCall;

                    Ok(ChatOutputPiece::ToolCallStart)
                }
                DecodedToken::Control { token_id } => {
                    Err(ChatOutputError::ControlTokenInContent { token_id })
                }
                DecodedToken::Text { completed_text } => Ok(ChatOutputPiece::Content {
                    text: completed_text,
                }),
            },
            ChatOutputSection::Reasoning => match decoded_token {
                DecodedToken::Control { token_id } if token_id == think_end => {
                    self.section = ChatOutputSection::Content;

                    Ok(ChatOutputPiece::ReasoningEnd)
                }
                DecodedToken::Control { token_id } => {
                    Err(ChatOutputError::ReasoningInterruptedByControlToken { token_id })
                }
                DecodedToken::Text { completed_text } => Ok(ChatOutputPiece::Reasoning {
                    text: completed_text,
                }),
            },
            ChatOutputSection::ToolCall => match decoded_token {
                DecodedToken::Control { token_id } if token_id == tool_call_end => {
                    self.section = ChatOutputSection::Content;

                    Ok(ChatOutputPiece::ToolCallEnd)
                }
                DecodedToken::Control { token_id } => {
                    Err(ChatOutputError::ToolCallInterruptedByControlToken { token_id })
                }
                DecodedToken::Text { completed_text } => Ok(ChatOutputPiece::ToolCallText {
                    text: completed_text,
                }),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
    use mist_chat_prompt::thinking_mode::ThinkingMode;
    use mist_incremental_text_decoder::decoded_token::DecodedToken;

    use super::ChatOutputSplitter;
    use crate::chat_output_error::ChatOutputError;
    use crate::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
    use crate::chat_output_piece::ChatOutputPiece;

    const MARKER_TOKEN_IDS: ChatOutputMarkerTokenIds = ChatOutputMarkerTokenIds {
        think_end: 16,
        tool_call_start: 40,
        tool_call_end: 41,
    };

    fn control(token_id: u32) -> DecodedToken {
        DecodedToken::Control { token_id }
    }

    #[test]
    fn reasoning_then_content_then_tool_call_follow_their_markers() {
        let mut splitter = ChatOutputSplitter::new(
            ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
            MARKER_TOKEN_IDS,
        );

        assert_eq!(
            [
                DecodedToken::Text {
                    completed_text: "a".to_owned(),
                },
                control(16),
                DecodedToken::Text {
                    completed_text: "b".to_owned(),
                },
                control(40),
                DecodedToken::Text {
                    completed_text: "c".to_owned(),
                },
                control(41),
                DecodedToken::Text {
                    completed_text: "d".to_owned(),
                },
            ]
            .map(|decoded_token| splitter.push(decoded_token).unwrap()),
            [
                ChatOutputPiece::Reasoning {
                    text: "a".to_owned()
                },
                ChatOutputPiece::ReasoningEnd,
                ChatOutputPiece::Content {
                    text: "b".to_owned()
                },
                ChatOutputPiece::ToolCallStart,
                ChatOutputPiece::ToolCallText {
                    text: "c".to_owned()
                },
                ChatOutputPiece::ToolCallEnd,
                ChatOutputPiece::Content {
                    text: "d".to_owned()
                },
            ]
        );
    }

    #[test]
    fn disabled_thinking_starts_in_the_content() {
        assert_eq!(
            ChatOutputSplitter::new(ThinkingMode::Disabled, MARKER_TOKEN_IDS)
                .push(DecodedToken::Text {
                    completed_text: "a".to_owned(),
                })
                .unwrap(),
            ChatOutputPiece::Content {
                text: "a".to_owned()
            }
        );
    }

    #[test]
    fn control_token_other_than_the_think_end_in_the_reasoning_is_rejected() {
        assert!(matches!(
            ChatOutputSplitter::new(
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
                MARKER_TOKEN_IDS
            )
            .push(control(26)),
            Err(ChatOutputError::ReasoningInterruptedByControlToken { token_id: 26 })
        ));
    }

    #[test]
    fn think_end_token_in_the_content_is_rejected() {
        assert!(matches!(
            ChatOutputSplitter::new(ThinkingMode::Disabled, MARKER_TOKEN_IDS).push(control(16)),
            Err(ChatOutputError::ControlTokenInContent { token_id: 16 })
        ));
    }

    #[test]
    fn control_token_other_than_the_tool_call_end_in_a_tool_call_is_rejected() {
        let mut splitter = ChatOutputSplitter::new(ThinkingMode::Disabled, MARKER_TOKEN_IDS);

        splitter.push(control(40)).unwrap();

        assert!(matches!(
            splitter.push(control(40)),
            Err(ChatOutputError::ToolCallInterruptedByControlToken { token_id: 40 })
        ));
    }
}
