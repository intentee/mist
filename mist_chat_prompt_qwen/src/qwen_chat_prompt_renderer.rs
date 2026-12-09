use serde_json::Map;
use serde_json::Value;

use mist_chat_prompt::chat_marker::ChatMarker;
use mist_chat_prompt::chat_message::ChatMessage;
use mist_chat_prompt::chat_prompt::ChatPrompt;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::reasoning_effort::ReasoningEffort;
use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_qwen_chat_template_variant::qwen_chat_dialect::QwenChatDialect;
use mist_qwen_chat_template_variant::qwen_retained_history_reasoning::QwenRetainedHistoryReasoning;
use mist_tool_call::tool_call::ToolCall;
use mist_tool_call::tool_declaration::ToolDeclaration;

use crate::constants::QWEN_FIXED_TEXTS;
use crate::qwen_chat_prompt_renderer_error::QwenChatPromptRendererError;
use crate::qwen_fixed_text::QwenFixedText;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QwenChatPromptRenderer {
    pub dialect: QwenChatDialect,
}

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
        let reasoning_effort_instruction = self.reasoning_effort_instruction(thinking_mode)?;
        let mut prompt = ChatPrompt::default();
        let system_content = match messages.first() {
            None => return Err(QwenChatPromptRendererError::NoMessages),
            Some(ChatMessage::System { content }) => Some(content.as_str()),
            Some(_) => None,
        };

        if tool_declarations.is_empty() {
            self.push_system_message(&mut prompt, reasoning_effort_instruction, system_content);
        } else {
            Self::push_tools_system_message(
                &mut prompt,
                reasoning_effort_instruction,
                tool_declarations,
                system_content,
            );
        }

        let last_user_message_index = messages
            .iter()
            .rposition(|message| matches!(message, ChatMessage::User { .. }))
            .ok_or(QwenChatPromptRendererError::NoUserMessage)?;

        messages
            .iter()
            .enumerate()
            .try_for_each(|(index, message)| {
                Self::push_message(
                    &mut prompt,
                    messages,
                    index,
                    message,
                    self.dialect.retained_history_reasoning(),
                    last_user_message_index,
                )
            })?;

        prompt.push_marker(ChatMarker::MessageStart);
        prompt.push_fixed_text(QwenFixedText::AssistantRoleAndLineEnd.text());
        prompt.push_marker(ChatMarker::ThinkStart);
        prompt.push_fixed_text(QwenFixedText::LineEnd.text());

        if thinking_mode == ThinkingMode::Disabled {
            prompt.push_fixed_text(QwenFixedText::LineEnd.text());
            prompt.push_marker(ChatMarker::ThinkEnd);
            prompt.push_fixed_text(QwenFixedText::ParagraphBreak.text());
        }

        Ok(prompt)
    }
}

impl QwenChatPromptRenderer {
    fn push_message(
        prompt: &mut ChatPrompt,
        messages: &[ChatMessage],
        index: usize,
        message: &ChatMessage,
        retained_history_reasoning: QwenRetainedHistoryReasoning,
        last_user_message_index: usize,
    ) -> Result<(), QwenChatPromptRendererError> {
        match message {
            ChatMessage::System { .. } => {
                if index != 0 {
                    return Err(QwenChatPromptRendererError::SystemMessageNotFirst { index });
                }
            }
            ChatMessage::User { content } => {
                Self::push_message_of_role(prompt, QwenFixedText::UserRole, content);
            }
            ChatMessage::Assistant {
                content,
                reasoning,
                tool_calls,
            } => {
                prompt.push_marker(ChatMarker::MessageStart);
                prompt.push_fixed_text(QwenFixedText::AssistantRoleAndLineEnd.text());

                let renders_reasoning = match retained_history_reasoning {
                    QwenRetainedHistoryReasoning::AfterLastUserMessage => {
                        index > last_user_message_index
                    }
                    QwenRetainedHistoryReasoning::EveryAssistantMessage => true,
                };

                if renders_reasoning {
                    prompt.push_marker(ChatMarker::ThinkStart);
                    prompt.push_fixed_text(QwenFixedText::LineEnd.text());
                    prompt.push_text(reasoning);
                    prompt.push_fixed_text(QwenFixedText::LineEnd.text());
                    prompt.push_marker(ChatMarker::ThinkEnd);
                    prompt.push_fixed_text(QwenFixedText::ParagraphBreak.text());
                }

                prompt.push_text(content);

                for (tool_call_index, tool_call) in tool_calls.iter().enumerate() {
                    if tool_call_index > 0 {
                        prompt.push_fixed_text(QwenFixedText::LineEnd.text());
                    } else if !content.is_empty() {
                        prompt.push_fixed_text(QwenFixedText::ParagraphBreak.text());
                    }

                    Self::push_tool_call(prompt, tool_call);
                }

                prompt.push_marker(ChatMarker::MessageEnd);
                prompt.push_fixed_text(QwenFixedText::LineEnd.text());
            }
            ChatMessage::ToolResponse { content } => {
                match index
                    .checked_sub(1)
                    .and_then(|previous_index| messages.get(previous_index))
                {
                    Some(ChatMessage::ToolResponse { .. }) => {}
                    Some(ChatMessage::Assistant { .. }) => {
                        prompt.push_marker(ChatMarker::MessageStart);
                        prompt.push_fixed_text(QwenFixedText::UserRole.text());
                    }
                    None | Some(ChatMessage::System { .. } | ChatMessage::User { .. }) => {
                        return Err(
                            QwenChatPromptRendererError::ToolResponseNotDirectlyAfterAssistant {
                                index,
                            },
                        );
                    }
                }

                prompt.push_fixed_text(QwenFixedText::LineEnd.text());
                prompt.push_marker(ChatMarker::ToolResponseStart);
                prompt.push_fixed_text(QwenFixedText::LineEnd.text());
                prompt.push_text(content);
                prompt.push_fixed_text(QwenFixedText::LineEnd.text());
                prompt.push_marker(ChatMarker::ToolResponseEnd);

                if !matches!(
                    messages.get(index.saturating_add(1)),
                    Some(ChatMessage::ToolResponse { .. })
                ) {
                    prompt.push_marker(ChatMarker::MessageEnd);
                    prompt.push_fixed_text(QwenFixedText::LineEnd.text());
                }
            }
        }

        Ok(())
    }

    fn push_message_of_role(prompt: &mut ChatPrompt, role: QwenFixedText, content: &str) {
        prompt.push_marker(ChatMarker::MessageStart);
        prompt.push_fixed_text(role.text());
        prompt.push_fixed_text(QwenFixedText::LineEnd.text());
        prompt.push_text(content);
        prompt.push_marker(ChatMarker::MessageEnd);
        prompt.push_fixed_text(QwenFixedText::LineEnd.text());
    }

    fn push_system_message(
        self,
        prompt: &mut ChatPrompt,
        reasoning_effort_instruction: Option<QwenFixedText>,
        system_content: Option<&str>,
    ) {
        let rendered_content = match self.dialect {
            QwenChatDialect::Qwen3_5 => system_content,
            QwenChatDialect::Qwen3_8 => system_content.filter(|content| !content.is_empty()),
        };
        let parts = reasoning_effort_instruction
            .map(QwenFixedText::text)
            .into_iter()
            .chain(rendered_content)
            .collect::<Vec<&str>>();

        if parts.is_empty() {
            return;
        }

        Self::push_message_of_role(
            prompt,
            QwenFixedText::SystemRole,
            &parts.join(QwenFixedText::ParagraphBreak.text()),
        );
    }

    fn push_tool_call(prompt: &mut ChatPrompt, ToolCall { name, arguments }: &ToolCall) {
        prompt.push_marker(ChatMarker::ToolCallStart);
        prompt.push_text(&format!("\n<function={name}>\n"));

        for (parameter_name, value) in arguments {
            prompt.push_text(&format!("<parameter={parameter_name}>\n"));
            prompt.push_text(&match value {
                Value::String(text) => text.clone(),
                other_value => other_value.to_string(),
            });
            prompt.push_fixed_text(QwenFixedText::LineEndAndParameterClosingTagLine.text());
        }

        prompt.push_fixed_text(QwenFixedText::FunctionClosingTagLine.text());
        prompt.push_marker(ChatMarker::ToolCallEnd);
    }

    fn push_tools_system_message(
        prompt: &mut ChatPrompt,
        reasoning_effort_instruction: Option<QwenFixedText>,
        tool_declarations: &[ToolDeclaration],
        system_content: Option<&str>,
    ) {
        prompt.push_marker(ChatMarker::MessageStart);
        prompt.push_fixed_text(QwenFixedText::SystemRoleAndLineEnd.text());

        if let Some(instructions) = reasoning_effort_instruction {
            prompt.push_fixed_text(instructions.text());
            prompt.push_fixed_text(QwenFixedText::ParagraphBreak.text());
        }

        prompt.push_fixed_text(QwenFixedText::ToolsHeading.text());

        for ToolDeclaration {
            name,
            description,
            parameters_schema,
        } in tool_declarations
        {
            let mut function = Map::new();

            function.insert("name".to_owned(), Value::String(name.clone()));

            if let Some(description) = description {
                function.insert("description".to_owned(), Value::String(description.clone()));
            }

            function.insert("parameters".to_owned(), parameters_schema.clone());
            prompt.push_fixed_text(QwenFixedText::LineEnd.text());
            prompt.push_text(
                &Value::Object(Map::from_iter([
                    ("type".to_owned(), Value::String("function".to_owned())),
                    ("function".to_owned(), Value::Object(function)),
                ]))
                .to_string(),
            );
        }

        prompt.push_fixed_text(QwenFixedText::ToolsEndAndCallFormat.text());
        prompt.push_marker(ChatMarker::ToolCallStart);
        prompt.push_fixed_text(QwenFixedText::ToolCallExample.text());
        prompt.push_marker(ChatMarker::ToolCallEnd);
        prompt.push_fixed_text(QwenFixedText::ToolCallReminderOpening.text());
        prompt.push_marker(ChatMarker::ToolCallStart);
        prompt.push_marker(ChatMarker::ToolCallEnd);
        prompt.push_fixed_text(QwenFixedText::ToolCallReminderClosing.text());

        if let Some(content) = system_content {
            prompt.push_fixed_text(QwenFixedText::ParagraphBreak.text());
            prompt.push_text(content);
        }

        prompt.push_marker(ChatMarker::MessageEnd);
        prompt.push_fixed_text(QwenFixedText::LineEnd.text());
    }

    const fn reasoning_effort_instruction(
        self,
        thinking_mode: ThinkingMode,
    ) -> Result<Option<QwenFixedText>, QwenChatPromptRendererError> {
        match self.dialect {
            QwenChatDialect::Qwen3_5 => match thinking_mode {
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested)
                | ThinkingMode::Disabled => Ok(None),
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(reasoning_effort)) => Err(
                    QwenChatPromptRendererError::ReasoningEffortForDialectWithoutEfforts {
                        dialect: self.dialect,
                        reasoning_effort,
                    },
                ),
            },
            QwenChatDialect::Qwen3_8 => match thinking_mode {
                ThinkingMode::Disabled
                | ThinkingMode::Enabled(ReasoningEffortRequest::Requested(
                    ReasoningEffort::Medium,
                )) => Ok(None),
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Low)) => {
                    Ok(Some(QwenFixedText::Qwen3_8LowReasoningInstructions))
                }
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(
                    ReasoningEffort::Xhigh,
                )) => Ok(Some(QwenFixedText::Qwen3_8XhighReasoningInstructions)),
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested) => Err(
                    QwenChatPromptRendererError::ThinkingWithoutReasoningEffort {
                        dialect: self.dialect,
                    },
                ),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_chat_prompt::chat_message::ChatMessage;
    use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
    use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
    use mist_chat_prompt::thinking_mode::ThinkingMode;
    use mist_qwen_chat_template_variant::qwen_chat_dialect::QwenChatDialect;

    use super::QwenChatPromptRenderer;
    use crate::qwen_chat_prompt_renderer_error::QwenChatPromptRendererError;

    #[test]
    fn conversation_without_messages_is_rejected() {
        assert!(matches!(
            QwenChatPromptRenderer {
                dialect: QwenChatDialect::Qwen3_5,
            }
            .render_with_generation_prompt(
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
            QwenChatPromptRenderer {
                dialect: QwenChatDialect::Qwen3_5,
            }
            .render_with_generation_prompt(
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
    fn qwen3_8_thinking_without_a_reasoning_effort_is_rejected() {
        assert!(matches!(
            QwenChatPromptRenderer {
                dialect: QwenChatDialect::Qwen3_8,
            }
            .render_with_generation_prompt(
                &[ChatMessage::User {
                    content: "Hello".to_owned(),
                }],
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested)
            ),
            Err(
                QwenChatPromptRendererError::ThinkingWithoutReasoningEffort {
                    dialect: QwenChatDialect::Qwen3_8
                }
            )
        ));
    }

    #[test]
    fn system_message_after_the_first_is_rejected() {
        assert!(matches!(
            QwenChatPromptRenderer {
                dialect: QwenChatDialect::Qwen3_5,
            }
            .render_with_generation_prompt(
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
            QwenChatPromptRenderer {
                dialect: QwenChatDialect::Qwen3_5,
            }
            .render_with_generation_prompt(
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
            Err(QwenChatPromptRendererError::ToolResponseNotDirectlyAfterAssistant { index: 1 })
        ));
    }
}
