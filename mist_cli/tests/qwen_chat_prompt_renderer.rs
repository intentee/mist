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
use mist_model_variant::generation_model_variant::GenerationModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_model_variant_qwen3_6_35b_a3b::qwen3_6_35b_a3b::Qwen3_6_35bA3b;
use mist_model_variant_qwen3_8_27b::qwen3_8_27b::Qwen3_8_27b;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tool_call::tool_call::ToolCall;
use mist_tool_call::tool_declaration::ToolDeclaration;

fn assert_decoded_prompt(
    variant: &dyn GenerationModelVariant,
    tokenizer: &ModelTokenizer,
    messages: &[ChatMessage],
    tool_declarations: &[ToolDeclaration],
    thinking_mode: ThinkingMode,
    expected_prompt: &str,
) {
    let chat_prompt_renderer = QwenChatPromptRenderer {
        dialect: variant.chat_dialect(),
    };
    let mut memoizing_tokenizer = MemoizingTokenizer::new(tokenizer);
    let chat_marker_token_ids = ChatMarkerTokenIds::new(&mut memoizing_tokenizer);
    let fixed_text_token_ids = FixedTextTokenIds::new(
        &chat_prompt_renderer.fixed_texts(),
        &mut memoizing_tokenizer,
    );
    let decoded_prompt = chat_prompt_renderer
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

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn consecutive_tool_calls_are_separated_by_a_newline(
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
        &Qwen3_5_0_8b::default(),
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
        "<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn consecutive_tool_responses_share_one_user_turn(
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
        &Qwen3_5_0_8b::default(),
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
        "<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\nAsk both tools.\n</think>\n\n<|im_end|>\n<|im_start|>user\n<tool_response>\nSunny\n</tool_response>\n<tool_response>\nWarm\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\nBoth answered.\n</think>\n\nSunny and warm.<|im_end|>\n<|im_start|>user\n<tool_response>\nLogged\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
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
        &Qwen3_5_0_8b::default(),
        tokenizer,
        &[user("Hello")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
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
        &Qwen3_5_0_8b::default(),
        tokenizer,
        &[user(" Hello \n")],
        &[],
        ThinkingMode::Disabled,
        "<|im_start|>user\n Hello \n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn reasoning_before_the_last_user_message_is_dropped(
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
        &Qwen3_5_0_8b::default(),
        tokenizer,
        &[user("2+2?"), assistant("4", "Add."), user("3+3?")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
        "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>\n<|im_start|>user\n3+3?<|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn system_message_opens_the_prompt(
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
        &Qwen3_5_0_8b::default(),
        tokenizer,
        &[system("Be brief."), user("Hello")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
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
        &Qwen3_5_0_8b::default(),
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
        "<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nChecking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn tools_are_declared_before_the_system_message_content(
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
        &Qwen3_5_0_8b::default(),
        tokenizer,
        &[system("Be brief."), user("Hello")],
        &[weather_tool_declaration()],
        ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested),
        concat!(
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n",
            r#"{"type":"function","function":{"name":"get_weather","description":"Weather of a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"#,
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>\n\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
        ),
    );
}

#[model_trial(models = [Qwen3_8_27b], fixture = Checkpoint)]
fn qwen3_8_xhigh_reasoning_effort_instruction_precedes_the_system_content_in_the_system_turn(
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
        &Qwen3_8_27b::default(),
        tokenizer,
        &[system("Be brief."), user("Hello")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Xhigh)),
        "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
}

#[model_trial(models = [Qwen3_8_27b], fixture = Checkpoint)]
fn qwen3_8_low_reasoning_effort_without_a_system_message_is_its_own_system_message(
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
        &Qwen3_8_27b::default(),
        tokenizer,
        &[user("Hello")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Low)),
        "<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
}

#[model_trial(models = [Qwen3_8_27b], fixture = Checkpoint)]
fn qwen3_8_medium_reasoning_effort_adds_no_instruction(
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
        &Qwen3_8_27b::default(),
        tokenizer,
        &[user("Hello")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Medium)),
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
}

#[model_trial(models = [Qwen3_8_27b], fixture = Checkpoint)]
fn qwen3_8_keeps_the_reasoning_of_earlier_assistant_messages(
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
        &Qwen3_8_27b::default(),
        tokenizer,
        &[user("2+2?"), assistant("4", "Add."), user("3+3?")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Low)),
        "<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\nAdd.\n</think>\n\n4<|im_end|>\n<|im_start|>user\n3+3?<|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
}

#[model_trial(models = [Qwen3_8_27b], fixture = Checkpoint)]
fn qwen3_8_empty_system_message_leaves_only_the_reasoning_effort_instruction(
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
        &Qwen3_8_27b::default(),
        tokenizer,
        &[system(""), user("Hello")],
        &[],
        ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Low)),
        "<|im_start|>system\nReasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
}

#[model_trial(models = [Qwen3_8_27b], fixture = Checkpoint)]
fn qwen3_8_disabled_thinking_closes_the_think_block_without_instructions(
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
        &Qwen3_8_27b::default(),
        tokenizer,
        &[system("Be brief."), user("Hello")],
        &[],
        ThinkingMode::Disabled,
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
}

#[model_trial(models = [Qwen3_6_35bA3b], fixture = Checkpoint)]
fn mixture_of_experts_disabled_thinking_closes_the_think_block_without_instructions(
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
        &Qwen3_6_35bA3b::default(),
        tokenizer,
        &[system("Be brief."), user("Hello")],
        &[],
        ThinkingMode::Disabled,
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    );
}

#[model_trial(models = [Qwen3_8_27b], fixture = Checkpoint)]
fn qwen3_8_xhigh_reasoning_effort_instruction_precedes_the_tools(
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
        &Qwen3_8_27b::default(),
        tokenizer,
        &[system("Be brief."), user("Hello")],
        &[weather_tool_declaration()],
        ThinkingMode::Enabled(ReasoningEffortRequest::Requested(ReasoningEffort::Xhigh)),
        concat!(
            "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n",
            r#"{"type":"function","function":{"name":"get_weather","description":"Weather of a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"#,
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>\n\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
        ),
    );
}
