use serde_json::Map;
use serde_json::Value;
use serde_json::json;

use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::chat_message::ChatMessage;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_chat_prompt::reasoning_effort::ReasoningEffort;
use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_chat_prompt_qwen::qwen_chat_prompt_renderer::QwenChatPromptRenderer;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tool_call::tool_call::ToolCall;
use mist_tool_call::tool_declaration::ToolDeclaration;

fn assert_decoded_prompt(
    tokenizer: &ModelTokenizer,
    messages: &[ChatMessage],
    tool_declarations: &[ToolDeclaration],
    thinking_mode: ThinkingMode,
    expected_prompt: &str,
) {
    let mut memoizing_tokenizer = MemoizingTokenizer::new(tokenizer);
    let chat_marker_token_ids = ChatMarkerTokenIds::new(&mut memoizing_tokenizer);
    let fixed_text_token_ids = FixedTextTokenIds::new(
        &QwenChatPromptRenderer.fixed_texts(),
        &mut memoizing_tokenizer,
    );
    let decoded_prompt = QwenChatPromptRenderer
        .render_with_generation_prompt(messages, tool_declarations, thinking_mode)
        .map(|prompt| {
            prompt
                .encode(tokenizer, &chat_marker_token_ids, &fixed_text_token_ids)
                .map(|token_ids| tokenizer.decode(&token_ids))
        });

    assert!(
        matches!(&decoded_prompt, Ok(Ok(Ok(decoded))) if decoded == expected_prompt),
        "{decoded_prompt:?}"
    );
}

fn assistant(content: &str, reasoning: &str) -> ChatMessage {
    ChatMessage::Assistant {
        content: content.to_owned(),
        reasoning: reasoning.to_owned(),
        tool_calls: Vec::new(),
    }
}

fn city_arguments(city: &str) -> Map<String, Value> {
    let mut arguments = Map::new();

    arguments.insert("city".to_owned(), Value::from(city));

    arguments
}

fn system(content: &str) -> ChatMessage {
    ChatMessage::System {
        content: content.to_owned(),
    }
}

fn tool_response(content: &str) -> ChatMessage {
    ChatMessage::ToolResponse {
        content: content.to_owned(),
    }
}

fn user(content: &str) -> ChatMessage {
    ChatMessage::User {
        content: content.to_owned(),
    }
}

fn weather_tool_call(arguments: Map<String, Value>) -> ToolCall {
    ToolCall {
        name: "get_weather".to_owned(),
        arguments,
    }
}

fn weather_tool_declaration() -> ToolDeclaration {
    ToolDeclaration {
        name: "get_weather".to_owned(),
        description: Some("Weather of a city.".to_owned()),
        parameters_schema: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }
}

#[model_trial(fixture = Checkpoint)]
fn consecutive_tool_calls_are_rendered_in_order(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert_decoded_prompt(
        tokenizer,
        &[
            user("Weather?"),
            ChatMessage::Assistant {
                content: String::new(),
                reasoning: String::new(),
                tool_calls: vec![
                    weather_tool_call(city_arguments("Paris")),
                    weather_tool_call(city_arguments("Rome")),
                ],
            },
        ],
        &[],
        ThinkingMode::Disabled,
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>assistant\n<think></think>",
    );
}

#[model_trial(fixture = Checkpoint)]
fn consecutive_tool_responses_render_as_separate_tool_turns(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert_decoded_prompt(
        tokenizer,
        &[
            user("Weather?"),
            assistant("", "Ask both tools."),
            tool_response("Sunny"),
            tool_response("Warm"),
            assistant("Sunny and warm.", "Both answered."),
            tool_response("Logged"),
        ],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>Ask both tools.</think><|im_end|>\n<|im_start|>tool\nSunny\n<|im_end|>\n<|im_start|>tool\nWarm\n<|im_end|>\n<|im_start|>assistant\n<think>Both answered.</think>Sunny and warm.<|im_end|>\n<|im_start|>tool\nLogged\n<|im_end|>\n<|im_start|>assistant\n<think>",
    );
}

#[model_trial(fixture = Checkpoint)]
fn enabled_thinking_leaves_the_think_block_open(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert_decoded_prompt(
        tokenizer,
        &[user("Hello")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>",
    );
}

#[model_trial(fixture = Checkpoint)]
fn message_text_is_rendered_verbatim(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert_decoded_prompt(
        tokenizer,
        &[user(" Hello \n")],
        &[],
        ThinkingMode::Disabled,
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n Hello \n<|im_end|>\n<|im_start|>assistant\n<think></think>",
    );
}

#[model_trial(fixture = Checkpoint)]
fn reasoning_in_earlier_assistant_turns_is_preserved(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert_decoded_prompt(
        tokenizer,
        &[user("2+2?"), assistant("4", "Add."), user("3+3?")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>Add.</think>4<|im_end|>\n<|im_start|>user\n3+3?<|im_end|>\n<|im_start|>assistant\n<think>",
    );
}

#[model_trial(fixture = Checkpoint)]
fn system_message_follows_the_control_system_message(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert_decoded_prompt(
        tokenizer,
        &[system("Be brief."), user("Hello")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>",
    );
}

#[model_trial(fixture = Checkpoint)]
fn tool_calls_follow_the_assistant_content(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    let mut paris_for_three_days = city_arguments("Paris");

    paris_for_three_days.insert("days".to_owned(), Value::from(3));

    assert_decoded_prompt(
        tokenizer,
        &[
            user("Weather?"),
            ChatMessage::Assistant {
                content: "Checking.".to_owned(),
                reasoning: String::new(),
                tool_calls: vec![weather_tool_call(paris_for_three_days)],
            },
        ],
        &[],
        ThinkingMode::Disabled,
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think></think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>assistant\n<think></think>",
    );
}

#[model_trial(fixture = Checkpoint)]
fn tools_are_declared_in_the_control_system_message(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert_decoded_prompt(
        tokenizer,
        &[system("Be brief."), user("Hello")],
        &[weather_tool_declaration()],
        ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
        concat!(
            "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            r#"{"type":"function","function":{"name":"get_weather","description":"Weather of a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"#,
            "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>"
        ),
    );
}

#[model_trial(fixture = Checkpoint)]
fn xhigh_reasoning_effort_instruction_precedes_the_tools(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert_decoded_prompt(
        tokenizer,
        &[system("Be brief."), user("Hello")],
        &[weather_tool_declaration()],
        ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Xhigh)),
        concat!(
            "<|im_start|>system\nReasoning effort is set to xhigh.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            r#"{"type":"function","function":{"name":"get_weather","description":"Weather of a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"#,
            "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>"
        ),
    );
}

#[model_trial(fixture = Checkpoint)]
fn low_reasoning_effort_sets_the_low_header(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert_decoded_prompt(
        tokenizer,
        &[user("Hello")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Low)),
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>",
    );
}

#[model_trial(fixture = Checkpoint)]
fn high_reasoning_effort_matches_the_default_enabled_header(
    ProvisionedCheckpoint {
        tokenizer:
            OpenedTokenizer {
                model_tokenizer: tokenizer,
                ..
            },
        ..
    }: &ProvisionedCheckpoint,
) {
    assert_decoded_prompt(
        tokenizer,
        &[user("Hello")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::High)),
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>",
    );
}
