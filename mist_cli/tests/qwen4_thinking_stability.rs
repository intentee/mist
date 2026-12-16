use std::net::SocketAddr;

use futures_util::future;
use serde_json::Map;
use serde_json::Value;
use serde_json::json;

use mist_end_to_end_check_harness::served_model::ServedModel;
use mist_end_to_end_check_macro::model_trial;
use mist_generation_stability_metrics::constants::DEFAULT_MIN_LOOP_FULL_CYCLES;
use mist_generation_stability_metrics::generation_stability_observation::GenerationStabilityObservation;
use mist_generation_stability_metrics::generation_stability_summary::GenerationStabilitySummary;
use mist_generation_stability_metrics::sequence_repetition_metrics::SequenceRepetitionMetrics;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

const MAX_P95_NGRAM_16_REPETITION_RATE: f64 = 0.10;
const BASE_STABILITY_SEED: u64 = 0x5157_454E_3453_5441;

fn coding_tools() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace source file by path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "grep_search",
                "description": "Search workspace source files for an exact symbol.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            }
        }
    ])
}

fn simple_stability_cases() -> Vec<StabilityPromptCase> {
    vec![
        StabilityPromptCase {
            name: "simple_arithmetic",
            messages: json!([{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]),
            tools: None,
        },
        StabilityPromptCase {
            name: "simple_fact",
            messages: json!([{"role": "user", "content": "Name the capital of Japan in one word."}]),
            tools: None,
        },
        StabilityPromptCase {
            name: "simple_prime",
            messages: json!([{"role": "user", "content": "What is the smallest prime number greater than 50?"}]),
            tools: None,
        },
    ]
}

fn coding_effort_comparison_cases() -> Vec<StabilityPromptCase> {
    vec![
        StabilityPromptCase {
            name: "rust_merge_intervals",
            messages: json!([{
                "role": "user",
                "content": "Write a panic-free Rust function `merge_intervals(intervals: &[(i64, i64)]) -> Vec<(i64, i64)>` that sorts and merges overlapping inclusive intervals. Handle empty input and touching boundaries."
            }]),
            tools: None,
        },
        StabilityPromptCase {
            name: "rust_async_mutex_deadlock",
            messages: json!([{
                "role": "user",
                "content": "Explain why holding a `std::sync::MutexGuard` across an `.await` point in Tokio can deadlock or fail to compile, and show the minimal idiomatic fix in Rust."
            }]),
            tools: None,
        },
        StabilityPromptCase {
            name: "rust_binary_search_bug",
            messages: json!([{
                "role": "user",
                "content": "Find all bugs in this Rust binary search: `fn bs(a: &[i32], t: i32) -> Option<usize> { let (mut l, mut r) = (0, a.len()); while l <= r { let m = (l + r) / 2; if a[m] == t { return Some(m); } if a[m] < t { l = m; } else { r = m; } } None }` and write the corrected version."
            }]),
            tools: None,
        },
        StabilityPromptCase {
            name: "rust_ring_buffer",
            messages: json!([{
                "role": "user",
                "content": "Implement a fixed-capacity generic ring buffer `RingBuffer<T>` in safe Rust with `new`, `push`, `pop`, and `len` using zero panicking indexing."
            }]),
            tools: None,
        },
    ]
}

fn logic_and_agent_stability_cases() -> Vec<StabilityPromptCase> {
    vec![
        StabilityPromptCase {
            name: "logic_snail_well",
            messages: json!([{
                "role": "user",
                "content": "A snail climbs 3 meters up a 10-meter well each day and slides down 2 meters each night. On which day does it reach the top? Give a concise proof."
            }]),
            tools: None,
        },
        StabilityPromptCase {
            name: "logic_mislabeled_boxes",
            messages: json!([{
                "role": "user",
                "content": "Three closed boxes are labeled Apples, Oranges, and Mixed. Every label is wrong. You may draw one fruit from one box. Which box do you pick from and how do you relabel all three?"
            }]),
            tools: None,
        },
        StabilityPromptCase {
            name: "agent_tool_search",
            messages: json!([
                {"role": "system", "content": "You are a coding assistant. Use tools when inspecting files."},
                {"role": "user", "content": "Locate where `OpenAiReasoningEffort` is defined in the repository."}
            ]),
            tools: Some(coding_tools),
        },
        StabilityPromptCase {
            name: "agent_tool_read_file",
            messages: json!([
                {"role": "system", "content": "You are a coding assistant. Use tools when inspecting files."},
                {"role": "user", "content": "Read `Cargo.toml` to check the workspace Rust edition."}
            ]),
            tools: Some(coding_tools),
        },
        StabilityPromptCase {
            name: "agent_multiturn_after_tool",
            messages: json!([
                {"role": "system", "content": "You are a coding assistant. Answer concisely after tool results."},
                {"role": "user", "content": "What Rust edition does the workspace use?"},
                {
                    "role": "assistant",
                    "reasoning_content": "I should read Cargo.toml to verify the workspace edition.",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"}
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "[workspace.package]\nedition = \"2024\"\n"
                }
            ]),
            tools: Some(coding_tools),
        },
    ]
}

fn all_stability_cases() -> Vec<StabilityPromptCase> {
    let mut cases = simple_stability_cases();
    cases.extend(coding_effort_comparison_cases());
    cases.extend(logic_and_agent_stability_cases());
    cases
}

fn serialize_tool_calls_text(tool_calls: Option<&Value>) -> String {
    let Some(items) = tool_calls.and_then(Value::as_array) else {
        return String::new();
    };
    let mut serialized = String::new();
    for call in items {
        if let Some(name) = call.pointer("/function/name").and_then(Value::as_str) {
            serialized.push_str(name);
            serialized.push('\n');
        }
        if let Some(arguments) = call.pointer("/function/arguments").and_then(Value::as_str) {
            serialized.push_str(arguments);
            serialized.push('\n');
        }
    }
    serialized
}

fn observe_chat_response(
    model_tokenizer: &ModelTokenizer,
    case_name: &str,
    response: &SocketJsonResponse,
) -> Option<GenerationStabilityObservation> {
    let finish_reason = response
        .field("/choices/0/finish_reason")
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default();
    let reasoning_text = response
        .field("/choices/0/message/reasoning_content")
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default();
    let content_text = response
        .field("/choices/0/message/content")
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default();
    let tool_calls = response.field("/choices/0/message/tool_calls");
    let has_tool_calls = tool_calls
        .as_ref()
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty());
    let tool_calls_text = serialize_tool_calls_text(tool_calls.as_ref());

    let reasoning_tokens = if reasoning_text.is_empty() {
        Vec::new()
    } else {
        model_tokenizer.encode(&reasoning_text).ok()?
    };
    let content_tokens = if content_text.is_empty() {
        Vec::new()
    } else {
        model_tokenizer.encode(&content_text).ok()?
    };
    let tool_call_tokens = if tool_calls_text.is_empty() {
        Vec::new()
    } else {
        model_tokenizer.encode(&tool_calls_text).ok()?
    };

    let mut sections = Vec::new();
    for section_tokens in [&reasoning_tokens, &content_tokens, &tool_call_tokens] {
        if !section_tokens.is_empty() {
            sections.push(SequenceRepetitionMetrics::from_tokens(section_tokens).ok()?);
        }
    }
    let repetition = SequenceRepetitionMetrics::combine_sections(&sections).ok()?;
    let completed_naturally = finish_reason == "stop" || finish_reason == "tool_calls";
    let closed_thinking = !content_text.trim().is_empty() || has_tool_calls;

    eprintln!(
        "stability[{case_name}]: finish={finish_reason}, think_toks={}, content_toks={}, tool_toks={}, rep4={:.3}, rep16={:.3}, cycle={:?}",
        reasoning_tokens.len(),
        content_tokens.len(),
        tool_call_tokens.len(),
        repetition.ngram_4_repetition_rate,
        repetition.ngram_16_repetition_rate,
        repetition.most_repeated_periodic_cycle,
    );

    Some(GenerationStabilityObservation {
        prompt_name: case_name.to_owned(),
        repetition,
        completed_naturally,
        closed_thinking,
        thinking_token_count: reasoning_tokens.len(),
    })
}

async fn run_suite_with_effort(
    address: SocketAddr,
    served_model_id: &str,
    model_tokenizer: &ModelTokenizer,
    cases: &[StabilityPromptCase],
    reasoning_effort: Option<&str>,
    seed_offset: u64,
) -> GenerationStabilitySummary {
    let requests = cases.iter().enumerate().map(
        |(
            case_index,
            StabilityPromptCase {
                name,
                messages,
                tools,
            },
        )| {
            let mut body = Map::new();
            body.insert("model".to_owned(), json!(served_model_id));
            body.insert("messages".to_owned(), messages.clone());
            body.insert(
                "seed".to_owned(),
                json!(
                    BASE_STABILITY_SEED
                        .wrapping_add(seed_offset)
                        .wrapping_add(u64::try_from(case_index).unwrap_or(u64::MAX))
                ),
            );
            if let Some(effort) = reasoning_effort {
                body.insert("reasoning_effort".to_owned(), json!(effort));
            }
            if let Some(build_tools) = tools {
                body.insert("tools".to_owned(), build_tools());
            }
            let payload = Value::Object(body);
            async move {
                let response =
                    SocketJsonResponse::post(address, "/v1/chat/completions", &payload).await;
                (*name, response)
            }
        },
    );

    let responses = future::join_all(requests).await;
    let mut observations = Vec::with_capacity(cases.len());
    for (name, response) in responses {
        assert!(
            matches!(&response, Ok(resp) if resp.status.is_success()),
            "stability case {name} (effort={reasoning_effort:?}) HTTP failure: {response:?}"
        );
        if let Ok(resp) = response {
            let observation = observe_chat_response(model_tokenizer, name, &resp);
            assert!(
                observation.is_some(),
                "stability case {name} (effort={reasoning_effort:?}) produced empty or unencodable output"
            );
            if let Some(obs) = observation {
                observations.push(obs);
            }
        }
    }

    assert_eq!(
        observations.len(),
        cases.len(),
        "every stability prompt must yield a valid observation"
    );

    let summary =
        GenerationStabilitySummary::from_observations(&observations, DEFAULT_MIN_LOOP_FULL_CYCLES);
    assert!(summary.is_ok(), "summary computation failed: {summary:?}");
    summary.unwrap_or(GenerationStabilitySummary {
        observation_count: 0,
        loop_free_rate: 0.0,
        natural_completion_rate: 0.0,
        closed_thinking_rate: 0.0,
        p95_ngram_16_repetition_rate: 1.0,
        max_periodic_full_cycles: usize::MAX,
        median_thinking_tokens: 0,
        max_thinking_tokens: 0,
    })
}

async fn verify_invalid_chat_sampling_and_effort_rejections(
    address: SocketAddr,
    served_model_id: &str,
) {
    let invalid_requests: [(&str, Value, &str, Option<&str>); 6] = [
        (
            "untrained_medium_effort",
            json!({
                "model": served_model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "medium"
            }),
            "request_body_rejected",
            None,
        ),
        (
            "greedy_temperature_override",
            json!({
                "model": served_model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.0
            }),
            "unsupported_sampling_parameter_value",
            Some("temperature"),
        ),
        (
            "non_thinking_temperature_override",
            json!({
                "model": served_model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": "disabled",
                "temperature": 1.0
            }),
            "unsupported_sampling_parameter_value",
            Some("temperature"),
        ),
        (
            "mismatched_top_p",
            json!({
                "model": served_model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "top_p": 0.5
            }),
            "unsupported_sampling_parameter_value",
            Some("top_p"),
        ),
        (
            "mismatched_top_k",
            json!({
                "model": served_model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "top_k": 50
            }),
            "unsupported_sampling_parameter_value",
            Some("top_k"),
        ),
        (
            "conflicting_thinking_and_effort_none",
            json!({
                "model": served_model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": "enabled",
                "reasoning_effort": "none"
            }),
            "thinking_enabled_with_reasoning_effort_none",
            Some("reasoning_effort"),
        ),
    ];

    for (label, body, expected_code, expected_param) in invalid_requests {
        let response = SocketJsonResponse::post(address, "/v1/chat/completions", &body).await;
        assert!(
            matches!(&response, Ok(resp) if resp.status.as_u16() == 400
                && resp.field("/error/code") == Some(json!(expected_code))
                && resp.field("/error/param") == Some(json!(expected_param))),
            "expected HTTP 400 ({expected_code}, param={expected_param:?}) for {label}, got {response:?}"
        );
    }
}

#[model_trial(fixture = Served)]
async fn served_qwen4_default_thinking_is_stable_and_enforces_sampling(
    ServedModel {
        address,
        model_id,
        model_tokenizer,
    }: &ServedModel,
) {
    let all_cases = all_stability_cases();
    let default_summary =
        run_suite_with_effort(*address, model_id, model_tokenizer, &all_cases, None, 0).await;

    verify_invalid_chat_sampling_and_effort_rejections(*address, model_id).await;

    eprintln!("stability summary (default): {default_summary:?}");

    assert!(
        (default_summary.loop_free_rate - 1.0).abs() < 1e-12,
        "default thinking suite must be 100% loop-free: {default_summary:?}"
    );
    assert!(
        (default_summary.natural_completion_rate - 1.0).abs() < 1e-12,
        "default thinking suite must terminate naturally without truncation: {default_summary:?}"
    );
    assert!(
        (default_summary.closed_thinking_rate - 1.0).abs() < 1e-12,
        "default thinking suite must close thinking on every prompt: {default_summary:?}"
    );
    assert!(
        default_summary.p95_ngram_16_repetition_rate <= MAX_P95_NGRAM_16_REPETITION_RATE
            && default_summary.max_periodic_full_cycles <= 2,
        "default repetition/cycle gate failed (max_rep={MAX_P95_NGRAM_16_REPETITION_RATE}, max_cycles=2): {default_summary:?}"
    );
    assert!(
        default_summary.median_thinking_tokens > 0,
        "default chat completions must activate Qwen4 native thinking: {default_summary:?}"
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_low_and_high_efforts_are_stable_and_ordered(
    ServedModel {
        address,
        model_id,
        model_tokenizer,
    }: &ServedModel,
) {
    let effort_cases = coding_effort_comparison_cases();
    let (low_summary, high_summary) = future::join(
        run_suite_with_effort(
            *address,
            model_id,
            model_tokenizer,
            &effort_cases,
            Some("low"),
            100,
        ),
        run_suite_with_effort(
            *address,
            model_id,
            model_tokenizer,
            &effort_cases,
            Some("high"),
            100,
        ),
    )
    .await;

    eprintln!("stability summaries (efforts): low={low_summary:?}, high={high_summary:?}");

    assert!(
        (low_summary.loop_free_rate - 1.0).abs() < 1e-12
            && (low_summary.natural_completion_rate - 1.0).abs() < 1e-12
            && (low_summary.closed_thinking_rate - 1.0).abs() < 1e-12
            && low_summary.p95_ngram_16_repetition_rate <= MAX_P95_NGRAM_16_REPETITION_RATE
            && low_summary.max_periodic_full_cycles <= 2,
        "low effort suite failed stability gate: {low_summary:?}"
    );
    assert!(
        (high_summary.loop_free_rate - 1.0).abs() < 1e-12
            && (high_summary.natural_completion_rate - 1.0).abs() < 1e-12
            && (high_summary.closed_thinking_rate - 1.0).abs() < 1e-12
            && high_summary.p95_ngram_16_repetition_rate <= MAX_P95_NGRAM_16_REPETITION_RATE
            && high_summary.max_periodic_full_cycles <= 2
            && high_summary.median_thinking_tokens > 0,
        "high effort suite failed stability gate: {high_summary:?}"
    );
    assert!(
        low_summary.median_thinking_tokens < high_summary.median_thinking_tokens,
        "low effort ({}) must think strictly less than high effort ({})",
        low_summary.median_thinking_tokens,
        high_summary.median_thinking_tokens
    );
}

struct StabilityPromptCase {
    name: &'static str,
    messages: Value,
    tools: Option<fn() -> Value>,
}
