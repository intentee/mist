use serde_json::Map;
use serde_json::Value;

use mist_chat_prompt::chat_marker::ChatMarker;
use mist_chat_prompt::chat_message::ChatMessage;
use mist_chat_prompt::chat_prompt::ChatPrompt;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::chat_text_location::ChatTextLocation;
use mist_chat_prompt::reasoning_effort::ReasoningEffort;
use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_tool_call::tool_call::ToolCall;
use mist_tool_call::tool_declaration::ToolDeclaration;

use crate::constants::QWEN_FIXED_TEXTS;
use crate::qwen_chat_prompt_renderer_error::QwenChatPromptRendererError;
use crate::qwen_fixed_text::QwenFixedText;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct QwenChatPromptRenderer;

impl ChatPromptRenderer for QwenChatPromptRenderer {
    type Error = QwenChatPromptRendererError;

    fn fixed_texts(&self) -> Vec<&'static str> {
        QWEN_FIXED_TEXTS.map(QwenFixedText::text).to_vec()
    }

    fn render_with_generation_prompt(
        &self,
        messages: &[ChatMessage],
        tool_declarations: &[ToolDeclaration],
        thinking_mode: ThinkingMode,
    ) -> Result<ChatPrompt, QwenChatPromptRendererError> {
        if messages.is_empty() {
            return Err(QwenChatPromptRendererError::NoMessages);
        }
        if !messages
            .iter()
            .any(|message| matches!(message, ChatMessage::User { .. }))
        {
            return Err(QwenChatPromptRendererError::NoUserMessage);
        }

        let mut prompt = ChatPrompt::default();
        Self::push_control_system_message(&mut prompt, thinking_mode, tool_declarations);

        messages
            .iter()
            .enumerate()
            .try_for_each(|(index, message)| {
                Self::push_message(&mut prompt, messages, index, message)
            })?;

        prompt.push_marker(ChatMarker::MessageStart);
        prompt.push_fixed_text(QwenFixedText::AssistantRoleAndLineEnd.text());
        prompt.push_marker(ChatMarker::ThinkStart);

        if thinking_mode == ThinkingMode::Disabled {
            prompt.push_marker(ChatMarker::ThinkEnd);
        }

        Ok(prompt)
    }
}

impl QwenChatPromptRenderer {
    fn push_control_system_message(
        prompt: &mut ChatPrompt,
        thinking_mode: ThinkingMode,
        tool_declarations: &[ToolDeclaration],
    ) {
        prompt.push_marker(ChatMarker::MessageStart);
        prompt.push_fixed_text(Self::system_effort_header(thinking_mode).text());

        if !tool_declarations.is_empty() {
            prompt.push_fixed_text(QwenFixedText::ParagraphBreak.text());
            prompt.push_fixed_text(QwenFixedText::ToolsHeading.text());

            for (
                tool_index,
                ToolDeclaration {
                    name,
                    description,
                    parameters_schema,
                },
            ) in tool_declarations.iter().enumerate()
            {
                let mut function = Map::new();

                function.insert("name".to_owned(), Value::String(name.clone()));

                if let Some(description) = description {
                    function.insert("description".to_owned(), Value::String(description.clone()));
                }

                function.insert("parameters".to_owned(), parameters_schema.clone());
                prompt.push_located_text(
                    &Value::Object(Map::from_iter([
                        ("type".to_owned(), Value::String("function".to_owned())),
                        ("function".to_owned(), Value::Object(function)),
                    ]))
                    .to_string(),
                    ChatTextLocation::ToolDeclaration { tool_index },
                );
                prompt.push_fixed_text(QwenFixedText::LineEnd.text());
            }

            prompt.push_fixed_text(QwenFixedText::ToolsEndAndCallFormat.text());
            prompt.push_marker(ChatMarker::ToolCallStart);
            prompt.push_fixed_text(QwenFixedText::ToolCallExample.text());
            prompt.push_marker(ChatMarker::ToolCallEnd);
        }

        prompt.push_marker(ChatMarker::MessageEnd);
        prompt.push_fixed_text(QwenFixedText::LineEnd.text());
    }

    fn push_message(
        prompt: &mut ChatPrompt,
        messages: &[ChatMessage],
        index: usize,
        message: &ChatMessage,
    ) -> Result<(), QwenChatPromptRendererError> {
        match message {
            ChatMessage::System { content } => {
                if index != 0 {
                    return Err(QwenChatPromptRendererError::SystemMessageNotFirst { index });
                }
                Self::push_role_message(
                    prompt,
                    QwenFixedText::SystemRoleAndLineEnd,
                    content,
                    index,
                );
            }
            ChatMessage::User { content } => {
                Self::push_role_message(prompt, QwenFixedText::UserRoleAndLineEnd, content, index);
            }
            ChatMessage::Assistant {
                content,
                reasoning,
                tool_calls,
            } => {
                prompt.push_marker(ChatMarker::MessageStart);
                prompt.push_fixed_text(QwenFixedText::AssistantRoleAndLineEnd.text());
                prompt.push_marker(ChatMarker::ThinkStart);

                let trimmed_reasoning = reasoning.trim();
                if !trimmed_reasoning.is_empty() {
                    prompt.push_located_text(
                        trimmed_reasoning,
                        ChatTextLocation::MessageReasoningContent {
                            message_index: index,
                        },
                    );
                }

                prompt.push_marker(ChatMarker::ThinkEnd);

                let trimmed_content = content.trim();
                if !trimmed_content.is_empty() {
                    prompt.push_located_text(
                        trimmed_content,
                        ChatTextLocation::MessageContent {
                            message_index: index,
                        },
                    );
                }

                for (tool_call_index, tool_call) in tool_calls.iter().enumerate() {
                    Self::push_tool_call(prompt, tool_call, index, tool_call_index);
                }

                prompt.push_marker(ChatMarker::MessageEnd);
                prompt.push_fixed_text(QwenFixedText::LineEnd.text());
            }
            ChatMessage::ToolResponse { content } => {
                match index
                    .checked_sub(1)
                    .and_then(|previous_index| messages.get(previous_index))
                {
                    Some(ChatMessage::Assistant { .. } | ChatMessage::ToolResponse { .. }) => {}
                    None | Some(ChatMessage::System { .. } | ChatMessage::User { .. }) => {
                        return Err(
                            QwenChatPromptRendererError::ToolResponseRunNotAfterAssistant { index },
                        );
                    }
                }

                prompt.push_marker(ChatMarker::MessageStart);
                prompt.push_fixed_text(QwenFixedText::ToolRoleAndLineEnd.text());
                prompt.push_located_text(
                    content,
                    ChatTextLocation::MessageContent {
                        message_index: index,
                    },
                );
                prompt.push_fixed_text(QwenFixedText::LineEnd.text());
                prompt.push_marker(ChatMarker::MessageEnd);
                prompt.push_fixed_text(QwenFixedText::LineEnd.text());
            }
        }

        Ok(())
    }

    fn push_role_message(
        prompt: &mut ChatPrompt,
        role_and_line_end: QwenFixedText,
        content: &str,
        message_index: usize,
    ) {
        prompt.push_marker(ChatMarker::MessageStart);
        prompt.push_fixed_text(role_and_line_end.text());
        prompt.push_located_text(content, ChatTextLocation::MessageContent { message_index });
        prompt.push_marker(ChatMarker::MessageEnd);
        prompt.push_fixed_text(QwenFixedText::LineEnd.text());
    }

    fn push_tool_call(
        prompt: &mut ChatPrompt,
        ToolCall { name, arguments }: &ToolCall,
        message_index: usize,
        tool_call_index: usize,
    ) {
        let name_location = ChatTextLocation::ToolCallFunctionName {
            message_index,
            tool_call_index,
        };
        let arguments_location = ChatTextLocation::ToolCallFunctionArguments {
            message_index,
            tool_call_index,
        };
        prompt.push_marker(ChatMarker::ToolCallStart);
        prompt.push_located_text(&format!("\n<function={name}>\n"), name_location);

        for (parameter_name, value) in arguments {
            prompt.push_located_text(
                &format!("<parameter={parameter_name}>\n"),
                arguments_location,
            );
            prompt.push_located_text(
                &match value {
                    Value::String(text) => text.clone(),
                    other_value => other_value.to_string(),
                },
                arguments_location,
            );
            prompt.push_fixed_text(QwenFixedText::LineEndAndParameterClosingTagLine.text());
        }

        prompt.push_fixed_text(QwenFixedText::FunctionClosingTagLine.text());
        prompt.push_marker(ChatMarker::ToolCallEnd);
    }

    const fn system_effort_header(thinking_mode: ThinkingMode) -> QwenFixedText {
        match thinking_mode {
            ThinkingMode::Disabled => QwenFixedText::SystemEffortOffHeader,
            ThinkingMode::Enabled(
                ReasoningEffortRequest::NotRequested
                | ReasoningEffortRequest::Requested(ReasoningEffort::High),
            ) => QwenFixedText::SystemEffortHighHeader,
            ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Low)) => {
                QwenFixedText::SystemEffortLowHeader
            }
            ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Medium)) => {
                QwenFixedText::SystemEffortMediumHeader
            }
            ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Xhigh)) => {
                QwenFixedText::SystemEffortXhighHeader
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_chat_prompt::chat_message::ChatMessage;
    use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
    use mist_chat_prompt::reasoning_effort::ReasoningEffort;
    use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
    use mist_chat_prompt::thinking_mode::ThinkingMode;

    use super::QwenChatPromptRenderer;
    use crate::qwen_chat_prompt_renderer_error::QwenChatPromptRendererError;

    #[test]
    fn conversation_without_messages_is_rejected() {
        assert!(matches!(
            QwenChatPromptRenderer.render_with_generation_prompt(
                &[],
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested)
            ),
            Err(QwenChatPromptRendererError::NoMessages)
        ));
    }

    #[test]
    fn conversation_without_user_message_is_rejected() {
        assert!(matches!(
            QwenChatPromptRenderer.render_with_generation_prompt(
                &[ChatMessage::System {
                    content: "Be brief.".to_owned(),
                }],
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested)
            ),
            Err(QwenChatPromptRendererError::NoUserMessage)
        ));
    }

    #[test]
    fn reasoning_effort_headers_differ_across_modes() {
        let user_only = [ChatMessage::User {
            content: "Hello".to_owned(),
        }];
        let off = QwenChatPromptRenderer
            .render_with_generation_prompt(&user_only, &[], ThinkingMode::Disabled)
            .unwrap();
        let low = QwenChatPromptRenderer
            .render_with_generation_prompt(
                &user_only,
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Low)),
            )
            .unwrap();
        let medium = QwenChatPromptRenderer
            .render_with_generation_prompt(
                &user_only,
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Medium)),
            )
            .unwrap();
        let high = QwenChatPromptRenderer
            .render_with_generation_prompt(
                &user_only,
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::High)),
            )
            .unwrap();
        let default_enabled = QwenChatPromptRenderer
            .render_with_generation_prompt(
                &user_only,
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
            )
            .unwrap();
        let xhigh = QwenChatPromptRenderer
            .render_with_generation_prompt(
                &user_only,
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Xhigh)),
            )
            .unwrap();

        assert_eq!(high, default_enabled);
        assert_ne!(off, low);
        assert_ne!(low, medium);
        assert_ne!(medium, high);
        assert_ne!(high, xhigh);
    }

    #[test]
    fn system_message_after_the_first_is_rejected() {
        assert!(matches!(
            QwenChatPromptRenderer.render_with_generation_prompt(
                &[
                    ChatMessage::User {
                        content: "Hello".to_owned(),
                    },
                    ChatMessage::System {
                        content: "Be brief.".to_owned(),
                    },
                ],
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested)
            ),
            Err(QwenChatPromptRendererError::SystemMessageNotFirst { index: 1 })
        ));
    }

    #[test]
    fn tool_response_not_directly_after_an_assistant_message_is_rejected() {
        assert!(matches!(
            QwenChatPromptRenderer.render_with_generation_prompt(
                &[
                    ChatMessage::User {
                        content: "Hello".to_owned(),
                    },
                    ChatMessage::ToolResponse {
                        content: "Sunny".to_owned(),
                    },
                ],
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested)
            ),
            Err(QwenChatPromptRendererError::ToolResponseRunNotAfterAssistant { index: 1 })
        ));
    }
}
