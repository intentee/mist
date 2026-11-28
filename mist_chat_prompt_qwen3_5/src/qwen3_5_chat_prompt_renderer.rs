use serde_json::Map;
use serde_json::Value;

use mist_chat_dialect_qwen::qwen_chat_dialect::QwenChatDialect;
use mist_chat_dialect_qwen::qwen_retained_history_reasoning::QwenRetainedHistoryReasoning;
use mist_chat_prompt::chat_marker::ChatMarker;
use mist_chat_prompt::chat_message::ChatMessage;
use mist_chat_prompt::chat_prompt::ChatPrompt;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::reasoning_effort::ReasoningEffort;
use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_tool_call::tool_call::ToolCall;
use mist_tool_call::tool_declaration::ToolDeclaration;

use crate::constants::QWEN3_8_LOW_REASONING_INSTRUCTIONS;
use crate::constants::QWEN3_8_XHIGH_REASONING_INSTRUCTIONS;
use crate::qwen3_5_chat_prompt_renderer_error::Qwen3_5ChatPromptRendererError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5ChatPromptRenderer {
    pub dialect: QwenChatDialect,
}

impl ChatPromptRenderer for Qwen3_5ChatPromptRenderer {
    type Error = Qwen3_5ChatPromptRendererError;

    fn render_with_generation_prompt(
        &self,
        messages: &[ChatMessage],
        tool_declarations: &[ToolDeclaration],
        thinking_mode: ThinkingMode,
    ) -> Result<ChatPrompt, Qwen3_5ChatPromptRendererError> {
        let reasoning_effort_instruction = self.reasoning_effort_instruction(thinking_mode)?;
        let mut prompt = ChatPrompt::default();
        let system_content = match messages.first() {
            None => return Err(Qwen3_5ChatPromptRendererError::NoMessages),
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
            .ok_or(Qwen3_5ChatPromptRendererError::NoUserMessage)?;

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
        prompt.push_text("assistant\n");
        prompt.push_marker(ChatMarker::ThinkStart);
        prompt.push_text("\n");

        if thinking_mode == ThinkingMode::Disabled {
            prompt.push_text("\n");
            prompt.push_marker(ChatMarker::ThinkEnd);
            prompt.push_text("\n\n");
        }

        Ok(prompt)
    }
}

impl Qwen3_5ChatPromptRenderer {
    fn push_message(
        prompt: &mut ChatPrompt,
        messages: &[ChatMessage],
        index: usize,
        message: &ChatMessage,
        retained_history_reasoning: QwenRetainedHistoryReasoning,
        last_user_message_index: usize,
    ) -> Result<(), Qwen3_5ChatPromptRendererError> {
        match message {
            ChatMessage::System { .. } => {
                if index != 0 {
                    return Err(Qwen3_5ChatPromptRendererError::SystemMessageNotFirst { index });
                }
            }
            ChatMessage::User { content } => Self::push_message_of_role(prompt, "user", content),
            ChatMessage::Assistant {
                content,
                reasoning,
                tool_calls,
            } => {
                prompt.push_marker(ChatMarker::MessageStart);
                prompt.push_text("assistant\n");

                let renders_reasoning = match retained_history_reasoning {
                    QwenRetainedHistoryReasoning::AfterLastUserMessage => {
                        index > last_user_message_index
                    }
                    QwenRetainedHistoryReasoning::EveryAssistantMessage => true,
                };

                if renders_reasoning {
                    prompt.push_marker(ChatMarker::ThinkStart);
                    prompt.push_text("\n");
                    prompt.push_text(reasoning);
                    prompt.push_text("\n");
                    prompt.push_marker(ChatMarker::ThinkEnd);
                    prompt.push_text("\n\n");
                }

                prompt.push_text(content);

                for (tool_call_index, tool_call) in tool_calls.iter().enumerate() {
                    if tool_call_index > 0 {
                        prompt.push_text("\n");
                    } else if !content.is_empty() {
                        prompt.push_text("\n\n");
                    }

                    Self::push_tool_call(prompt, tool_call);
                }

                prompt.push_marker(ChatMarker::MessageEnd);
                prompt.push_text("\n");
            }
            ChatMessage::ToolResponse { content } => {
                match index
                    .checked_sub(1)
                    .and_then(|previous_index| messages.get(previous_index))
                {
                    Some(ChatMessage::ToolResponse { .. }) => {}
                    Some(ChatMessage::Assistant { .. }) => {
                        prompt.push_marker(ChatMarker::MessageStart);
                        prompt.push_text("user");
                    }
                    None | Some(ChatMessage::System { .. } | ChatMessage::User { .. }) => {
                        return Err(
                            Qwen3_5ChatPromptRendererError::ToolResponseNotDirectlyAfterAssistant {
                                index,
                            },
                        );
                    }
                }

                prompt.push_text("\n");
                prompt.push_marker(ChatMarker::ToolResponseStart);
                prompt.push_text("\n");
                prompt.push_text(content);
                prompt.push_text("\n");
                prompt.push_marker(ChatMarker::ToolResponseEnd);

                if !matches!(
                    messages.get(index.saturating_add(1)),
                    Some(ChatMessage::ToolResponse { .. })
                ) {
                    prompt.push_marker(ChatMarker::MessageEnd);
                    prompt.push_text("\n");
                }
            }
        }

        Ok(())
    }

    fn push_message_of_role(prompt: &mut ChatPrompt, role: &str, content: &str) {
        prompt.push_marker(ChatMarker::MessageStart);
        prompt.push_text(role);
        prompt.push_text("\n");
        prompt.push_text(content);
        prompt.push_marker(ChatMarker::MessageEnd);
        prompt.push_text("\n");
    }

    fn push_system_message(
        self,
        prompt: &mut ChatPrompt,
        reasoning_effort_instruction: Option<&str>,
        system_content: Option<&str>,
    ) {
        let rendered_content = match self.dialect {
            QwenChatDialect::Qwen3_5 => system_content,
            QwenChatDialect::Qwen3_8 => system_content.filter(|content| !content.is_empty()),
        };
        let parts = reasoning_effort_instruction
            .into_iter()
            .chain(rendered_content)
            .collect::<Vec<&str>>();

        if parts.is_empty() {
            return;
        }

        Self::push_message_of_role(prompt, "system", &parts.join("\n\n"));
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
            prompt.push_text("\n</parameter>\n");
        }

        prompt.push_text("</function>\n");
        prompt.push_marker(ChatMarker::ToolCallEnd);
    }

    fn push_tools_system_message(
        prompt: &mut ChatPrompt,
        reasoning_effort_instruction: Option<&str>,
        tool_declarations: &[ToolDeclaration],
        system_content: Option<&str>,
    ) {
        prompt.push_marker(ChatMarker::MessageStart);
        prompt.push_text("system\n");

        if let Some(instructions) = reasoning_effort_instruction {
            prompt.push_text(instructions);
            prompt.push_text("\n\n");
        }

        prompt.push_text("# Tools\n\nYou have access to the following functions:\n\n<tools>");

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
            prompt.push_text("\n");
            prompt.push_text(
                &Value::Object(Map::from_iter([
                    ("type".to_owned(), Value::String("function".to_owned())),
                    ("function".to_owned(), Value::Object(function)),
                ]))
                .to_string(),
            );
        }

        prompt.push_text("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
        prompt.push_marker(ChatMarker::ToolCallStart);
        prompt.push_text("\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n");
        prompt.push_marker(ChatMarker::ToolCallEnd);
        prompt.push_text("\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within ");
        prompt.push_marker(ChatMarker::ToolCallStart);
        prompt.push_marker(ChatMarker::ToolCallEnd);
        prompt.push_text(" XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");

        if let Some(content) = system_content {
            prompt.push_text("\n\n");
            prompt.push_text(content);
        }

        prompt.push_marker(ChatMarker::MessageEnd);
        prompt.push_text("\n");
    }

    const fn reasoning_effort_instruction(
        self,
        thinking_mode: ThinkingMode,
    ) -> Result<Option<&'static str>, Qwen3_5ChatPromptRendererError> {
        match self.dialect {
            QwenChatDialect::Qwen3_5 => match thinking_mode {
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested)
                | ThinkingMode::Disabled => Ok(None),
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(reasoning_effort)) => Err(
                    Qwen3_5ChatPromptRendererError::ReasoningEffortUnsupportedByDialect {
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
                    Ok(Some(QWEN3_8_LOW_REASONING_INSTRUCTIONS))
                }
                ThinkingMode::Enabled(ReasoningEffortRequest::Requested(
                    ReasoningEffort::Xhigh,
                )) => Ok(Some(QWEN3_8_XHIGH_REASONING_INSTRUCTIONS)),
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested) => Err(
                    Qwen3_5ChatPromptRendererError::ThinkingWithoutReasoningEffort {
                        dialect: self.dialect,
                    },
                ),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_chat_dialect_qwen::qwen_chat_dialect::QwenChatDialect;
    use mist_chat_prompt::chat_message::ChatMessage;
    use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
    use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
    use mist_chat_prompt::thinking_mode::ThinkingMode;

    use super::Qwen3_5ChatPromptRenderer;
    use crate::qwen3_5_chat_prompt_renderer_error::Qwen3_5ChatPromptRendererError;

    #[test]
    fn conversation_without_messages_is_rejected() {
        assert!(matches!(
            Qwen3_5ChatPromptRenderer {
                dialect: QwenChatDialect::Qwen3_5,
            }
            .render_with_generation_prompt(
                &[],
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested)
            ),
            Err(Qwen3_5ChatPromptRendererError::NoMessages)
        ));
    }

    #[test]
    fn conversation_without_user_message_is_rejected() {
        assert!(matches!(
            Qwen3_5ChatPromptRenderer {
                dialect: QwenChatDialect::Qwen3_5,
            }
            .render_with_generation_prompt(
                &[ChatMessage::System {
                    content: "Be brief.".to_owned(),
                }],
                &[],
                ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested)
            ),
            Err(Qwen3_5ChatPromptRendererError::NoUserMessage)
        ));
    }

    #[test]
    fn qwen3_8_thinking_without_a_reasoning_effort_is_rejected() {
        assert!(matches!(
            Qwen3_5ChatPromptRenderer {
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
                Qwen3_5ChatPromptRendererError::ThinkingWithoutReasoningEffort {
                    dialect: QwenChatDialect::Qwen3_8
                }
            )
        ));
    }

    #[test]
    fn system_message_after_the_first_is_rejected() {
        assert!(matches!(
            Qwen3_5ChatPromptRenderer {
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
            Err(Qwen3_5ChatPromptRendererError::SystemMessageNotFirst { index: 1 })
        ));
    }

    #[test]
    fn tool_response_not_directly_after_an_assistant_message_is_rejected() {
        assert!(matches!(
            Qwen3_5ChatPromptRenderer {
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
            Err(Qwen3_5ChatPromptRendererError::ToolResponseNotDirectlyAfterAssistant { index: 1 })
        ));
    }
}
