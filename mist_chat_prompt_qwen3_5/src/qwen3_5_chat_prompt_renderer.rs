use serde_json::Map;
use serde_json::Value;

use mist_chat_prompt::chat_marker::ChatMarker;
use mist_chat_prompt::chat_message::ChatMessage;
use mist_chat_prompt::chat_prompt::ChatPrompt;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_tool_call::tool_call::ToolCall;
use mist_tool_call::tool_declaration::ToolDeclaration;

use crate::qwen3_5_chat_prompt_renderer_error::Qwen3_5ChatPromptRendererError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5ChatPromptRenderer;

impl ChatPromptRenderer for Qwen3_5ChatPromptRenderer {
    type Error = Qwen3_5ChatPromptRendererError;

    fn render_with_generation_prompt(
        &self,
        messages: &[ChatMessage],
        tool_declarations: &[ToolDeclaration],
        thinking_mode: ThinkingMode,
    ) -> Result<ChatPrompt, Qwen3_5ChatPromptRendererError> {
        let mut prompt = ChatPrompt::default();
        let system_content = match messages.first() {
            None => return Err(Qwen3_5ChatPromptRendererError::NoMessages),
            Some(ChatMessage::System { content }) => Some(content.as_str()),
            Some(_) => None,
        };

        if tool_declarations.is_empty() {
            if let Some(content) = system_content {
                Self::push_message_of_role(&mut prompt, "system", content);
            }
        } else {
            Self::push_tools_system_message(&mut prompt, tool_declarations, system_content);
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

                if index > last_user_message_index {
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
        tool_declarations: &[ToolDeclaration],
        system_content: Option<&str>,
    ) {
        prompt.push_marker(ChatMarker::MessageStart);
        prompt
            .push_text("system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");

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
}

#[cfg(test)]
mod tests {
    use serde_json::Value;
    use serde_json::json;

    use mist_chat_prompt::chat_message::ChatMessage;
    use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
    use mist_chat_prompt::thinking_mode::ThinkingMode;
    use mist_tokenizer_tests::cached_qwen3_5_0_8b_tokenizer::cached_qwen3_5_0_8b_tokenizer;
    use mist_tool_call::tool_call::ToolCall;
    use mist_tool_call::tool_declaration::ToolDeclaration;

    use super::Qwen3_5ChatPromptRenderer;
    use crate::qwen3_5_chat_prompt_renderer_error::Qwen3_5ChatPromptRendererError;

    fn decoded_prompt(messages: &[ChatMessage], thinking_mode: ThinkingMode) -> String {
        decoded_prompt_with_tools(messages, &[], thinking_mode)
    }

    fn decoded_prompt_with_tools(
        messages: &[ChatMessage],
        tool_declarations: &[ToolDeclaration],
        thinking_mode: ThinkingMode,
    ) -> String {
        let tokenizer = cached_qwen3_5_0_8b_tokenizer().unwrap();

        tokenizer
            .decode(
                &Qwen3_5ChatPromptRenderer
                    .render_with_generation_prompt(messages, tool_declarations, thinking_mode)
                    .unwrap()
                    .encode(&tokenizer)
                    .unwrap(),
            )
            .unwrap()
    }

    fn user(content: &str) -> ChatMessage {
        ChatMessage::User {
            content: content.to_owned(),
        }
    }

    fn assistant(content: &str, reasoning: &str) -> ChatMessage {
        ChatMessage::Assistant {
            content: content.to_owned(),
            reasoning: reasoning.to_owned(),
            tool_calls: Vec::new(),
        }
    }

    fn tool_response(content: &str) -> ChatMessage {
        ChatMessage::ToolResponse {
            content: content.to_owned(),
        }
    }

    fn system(content: &str) -> ChatMessage {
        ChatMessage::System {
            content: content.to_owned(),
        }
    }

    fn weather_tool_declaration() -> ToolDeclaration {
        ToolDeclaration {
            name: "get_weather".to_owned(),
            description: Some("Weather of a city.".to_owned()),
            parameters_schema: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        }
    }

    fn tool_call(name: &str, arguments: &Value) -> ToolCall {
        ToolCall {
            name: name.to_owned(),
            arguments: arguments.as_object().cloned().unwrap(),
        }
    }

    #[test]
    fn tools_are_declared_before_the_system_message_content() {
        assert_eq!(
            decoded_prompt_with_tools(
                &[system("Be brief."), user("Hello")],
                &[weather_tool_declaration()],
                ThinkingMode::Enabled
            ),
            concat!(
                "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n",
                r#"{"type":"function","function":{"name":"get_weather","description":"Weather of a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"#,
                "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>\n\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
        );
    }

    #[test]
    fn tool_calls_follow_the_assistant_content() {
        assert_eq!(
            decoded_prompt(
                &[
                    user("Weather?"),
                    ChatMessage::Assistant {
                        content: "Checking.".to_owned(),
                        reasoning: String::new(),
                        tool_calls: vec![tool_call(
                            "get_weather",
                            &json!({"city": "Paris", "days": 3})
                        )],
                    },
                ],
                ThinkingMode::Disabled
            ),
            "<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nChecking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn consecutive_tool_calls_are_separated_by_a_newline() {
        assert_eq!(
            decoded_prompt(
                &[
                    user("Weather?"),
                    ChatMessage::Assistant {
                        content: String::new(),
                        reasoning: String::new(),
                        tool_calls: vec![
                            tool_call("get_weather", &json!({"city": "Paris"})),
                            tool_call("get_weather", &json!({"city": "Rome"})),
                        ],
                    },
                ],
                ThinkingMode::Disabled
            ),
            "<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn message_text_is_rendered_verbatim() {
        assert_eq!(
            decoded_prompt(&[user(" Hello \n")], ThinkingMode::Disabled),
            "<|im_start|>user\n Hello \n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn enabled_thinking_leaves_the_think_block_open() {
        assert_eq!(
            decoded_prompt(&[user("Hello")], ThinkingMode::Enabled),
            "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn system_message_opens_the_prompt() {
        assert_eq!(
            decoded_prompt(&[system("Be brief."), user("Hello")], ThinkingMode::Enabled),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn reasoning_before_the_last_user_message_is_dropped() {
        assert_eq!(
            decoded_prompt(
                &[user("2+2?"), assistant("4", "Add."), user("3+3?")],
                ThinkingMode::Enabled
            ),
            "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>\n<|im_start|>user\n3+3?<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn consecutive_tool_responses_share_one_user_turn() {
        assert_eq!(
            decoded_prompt(
                &[
                    user("Weather?"),
                    assistant("", "Ask both tools."),
                    tool_response("Sunny"),
                    tool_response("Warm"),
                    assistant("Sunny and warm.", "Both answered."),
                    tool_response("Logged"),
                ],
                ThinkingMode::Enabled
            ),
            "<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\nAsk both tools.\n</think>\n\n<|im_end|>\n<|im_start|>user\n<tool_response>\nSunny\n</tool_response>\n<tool_response>\nWarm\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\nBoth answered.\n</think>\n\nSunny and warm.<|im_end|>\n<|im_start|>user\n<tool_response>\nLogged\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn conversation_without_messages_is_rejected() {
        assert!(matches!(
            Qwen3_5ChatPromptRenderer.render_with_generation_prompt(
                &[],
                &[],
                ThinkingMode::Enabled
            ),
            Err(Qwen3_5ChatPromptRendererError::NoMessages)
        ));
    }

    #[test]
    fn conversation_without_user_message_is_rejected() {
        assert!(matches!(
            Qwen3_5ChatPromptRenderer.render_with_generation_prompt(
                &[system("Be brief.")],
                &[],
                ThinkingMode::Enabled
            ),
            Err(Qwen3_5ChatPromptRendererError::NoUserMessage)
        ));
    }

    #[test]
    fn system_message_after_the_first_is_rejected() {
        assert!(matches!(
            Qwen3_5ChatPromptRenderer.render_with_generation_prompt(
                &[user("Hello"), system("Be brief.")],
                &[],
                ThinkingMode::Enabled
            ),
            Err(Qwen3_5ChatPromptRendererError::SystemMessageNotFirst { index: 1 })
        ));
    }

    #[test]
    fn tool_response_not_directly_after_an_assistant_message_is_rejected() {
        assert!(matches!(
            Qwen3_5ChatPromptRenderer.render_with_generation_prompt(
                &[user("Hello"), tool_response("Sunny")],
                &[],
                ThinkingMode::Enabled
            ),
            Err(Qwen3_5ChatPromptRendererError::ToolResponseNotDirectlyAfterAssistant { index: 1 })
        ));
    }
}
