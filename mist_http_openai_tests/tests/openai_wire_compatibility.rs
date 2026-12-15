use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_byte_level_openai_api_router::tiny_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_openai_api_router::tiny_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;
use mist_http_test_client::json_response::JsonResponse;
use mist_http_test_client::server_sent_data::ServerSentData;

#[tokio::test]
async fn get_models_lists_the_served_model() {
    let response = JsonResponse::get(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/models",
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/object"),
            response.field("/data/0/id"),
            response.field("/data/0/object"),
            response.field("/data/0/owned_by"),
        ],
        [
            Some(json!(200)),
            Some(json!("list")),
            Some(json!(tiny_served_model_id())),
            Some(json!("model")),
            Some(json!("mist")),
        ]
    );
}

#[tokio::test]
async fn chat_completion_accepts_developer_role_high_effort_and_union_tool_schemas() {
    let response = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![
            u32::from(b'r'),
            259,
            u32::from(b'O'),
            u32::from(b'K'),
            257,
        ])
        .await
        .unwrap()
        .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [
                {"role": "developer", "content": "Be concise."},
                {"role": "user", "name": "alice", "content": [{"type": "text", "text": "Reply OK"}]}
            ],
            "stream": true,
            "stream_options": {"include_usage": true},
            "store": false,
            "reasoning_effort": "high",
            "max_completion_tokens": 32,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "description": "Zero-arg tool",
                        "strict": false
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "description": "Search with union arg",
                        "strict": false,
                        "parameters": {
                            "$schema": "http://json-schema.org/draft-07/schema#",
                            "type": "object",
                            "properties": {
                                "query": {
                                    "anyOf": [{"type": "string"}, {"type": "null"}]
                                }
                            },
                            "required": ["query"]
                        }
                    }
                }
            ]
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            response.collect_string_field("/choices/0/delta/reasoning_content"),
            response.collect_string_field("/choices/0/delta/content"),
        ],
        ["r".to_owned(), "OK".to_owned()]
    );
    assert_eq!(response.data.last(), Some(&ServerSentData::Done));
}

#[tokio::test]
async fn completion_accepts_text_prompt_and_defaults_optional_fields() {
    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'h'), u32::from(b'i'), 257])
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": "Hello"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/choices/0/text"),
            response.field("/choices/0/finish_reason"),
        ],
        [Some(json!(200)), Some(json!("hi")), Some(json!("stop")),]
    );
}

#[tokio::test]
async fn chat_completion_accepts_qwen4_presets_and_reasoning_alias() {
    let ok_non_thinking = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'o'), u32::from(b'k'), 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "reasoning": "prior", "content": "done"},
                {"role": "user", "content": "hi"}
            ],
            "reasoning_effort": "none",
            "max_tokens": 8,
            "temperature": f64::from(0.7_f32),
            "top_p": f64::from(0.80_f32),
            "top_k": 20,
            "n": 1,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "user": "u1",
            "metadata": {"trace": "t1"}
        }),
    )
    .await
    .unwrap();
    let ok_thinking = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![
            u32::from(b'r'),
            259,
            u32::from(b'o'),
            u32::from(b'k'),
            257,
        ])
        .await
        .unwrap()
        .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20
        }),
    )
    .await
    .unwrap();
    let store_true = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "store": true
        }),
    )
    .await
    .unwrap();
    let multi_n = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(ok_non_thinking.status.as_u16())),
            Some(json!(ok_thinking.status.as_u16())),
            ok_thinking.field("/choices/0/message/reasoning_content"),
            Some(json!(store_true.status.as_u16())),
            Some(json!(multi_n.status.as_u16())),
        ],
        [
            Some(json!(200)),
            Some(json!(200)),
            Some(json!("r")),
            Some(json!(400)),
            Some(json!(400)),
        ]
    );
}

#[tokio::test]
async fn chat_completion_rejects_sampling_overrides() {
    let mismatched_temp = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0
        }),
    )
    .await
    .unwrap();
    let mismatched_top_p = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "top_p": 0.5
        }),
    )
    .await
    .unwrap();
    let mismatched_top_k = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "top_k": 50
        }),
    )
    .await
    .unwrap();

    let mismatched_non_thinking_temp = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "temperature": 1.0
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(mismatched_temp.status.as_u16())),
            mismatched_temp.field("/error/code"),
            mismatched_temp.field("/error/param"),
            mismatched_top_p.field("/error/code"),
            mismatched_top_p.field("/error/param"),
            mismatched_top_k.field("/error/code"),
            mismatched_top_k.field("/error/param"),
            mismatched_non_thinking_temp.field("/error/code"),
            mismatched_non_thinking_temp.field("/error/param"),
        ],
        [
            Some(json!(400)),
            Some(json!("unsupported_sampling_parameter_value")),
            Some(json!("temperature")),
            Some(json!("unsupported_sampling_parameter_value")),
            Some(json!("top_p")),
            Some(json!("unsupported_sampling_parameter_value")),
            Some(json!("top_k")),
            Some(json!("unsupported_sampling_parameter_value")),
            Some(json!("temperature")),
        ]
    );
    assert_eq!(
        mismatched_temp
            .field("/error/message")
            .and_then(|value| value.as_str().map(|msg| msg.contains("thinking mode"))),
        Some(true)
    );
    assert_eq!(
        mismatched_non_thinking_temp
            .field("/error/message")
            .and_then(|value| value.as_str().map(|msg| msg.contains("non-thinking mode"))),
        Some(true)
    );
}

#[tokio::test]
async fn chat_completion_rejects_untrained_efforts_and_conflicts() {
    let untrained_medium = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium"
        }),
    )
    .await
    .unwrap();
    let conflicting_thinking = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "enabled",
            "reasoning_effort": "none"
        }),
    )
    .await
    .unwrap();
    let conflicting_reasoning = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [
                {"role": "user", "content": "earlier"},
                {
                    "role": "assistant",
                    "reasoning": "one",
                    "reasoning_content": "two",
                    "content": "done"
                },
                {"role": "user", "content": "hi"}
            ]
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(untrained_medium.status.as_u16())),
            conflicting_thinking.field("/error/code"),
            conflicting_thinking.field("/error/param"),
            conflicting_reasoning.field("/error/code"),
            conflicting_reasoning.field("/error/param"),
        ],
        [
            Some(json!(400)),
            Some(json!("thinking_enabled_with_reasoning_effort_none")),
            Some(json!("reasoning_effort")),
            Some(json!("conflicting_assistant_reasoning")),
            Some(json!("messages[1].reasoning_content")),
        ]
    );
}

#[tokio::test]
async fn chat_completion_enforces_stop_sequences_on_whole_and_streamed() {
    let tokens: Vec<u32> = b"helloSTOPworld"
        .iter()
        .copied()
        .map(u32::from)
        .chain([257])
        .collect();
    let whole = JsonResponse::post(
        scripted_byte_level_openai_api_router(tokens.clone())
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "max_completion_tokens": 32,
            "stop": "STOP"
        }),
    )
    .await
    .unwrap();
    let streamed = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(tokens)
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "max_completion_tokens": 32,
            "stream": true,
            "stop": ["END", "STOP"]
        }),
    )
    .await
    .unwrap();

    let streamed_with_holdback = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(
            b"helloCDtail"
                .iter()
                .copied()
                .map(u32::from)
                .chain([257])
                .collect(),
        )
        .await
        .unwrap()
        .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "max_completion_tokens": 32,
            "stream": true,
            "stop": ["ABCD", "CD"]
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(whole.status.as_u16())),
            whole.field("/choices/0/message/content"),
            whole.field("/choices/0/finish_reason"),
            Some(json!(
                streamed.collect_string_field("/choices/0/delta/content")
            )),
            Some(json!(
                streamed_with_holdback.collect_string_field("/choices/0/delta/content")
            )),
            Some(json!(streamed.data.last() == Some(&ServerSentData::Done))),
        ],
        [
            Some(json!(200)),
            Some(json!("hello")),
            Some(json!("stop")),
            Some(json!("hello")),
            Some(json!("hello")),
            Some(json!(true)),
        ]
    );
}

#[tokio::test]
async fn chat_completion_supports_streaming_and_thinking_with_json_schema() {
    let streamed_json = EventStreamResponse::post(
        tiny_byte_level_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "max_completion_tokens": 6,
            "stream": true,
            "response_format": {"type": "json_object"}
        }),
    )
    .await
    .unwrap();
    let thinking_tokens: Vec<u32> = b"think"
        .iter()
        .copied()
        .map(u32::from)
        .chain([259])
        .chain(b"{\"ok\":true}".iter().copied().map(u32::from))
        .chain([257])
        .collect();
    let thinking_json = JsonResponse::post(
        scripted_byte_level_openai_api_router(thinking_tokens)
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 32,
            "thinking": "enabled",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status",
                    "strict": true,
                    "schema": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": false
                    }
                }
            }
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(
                streamed_json.data.last() == Some(&ServerSentData::Done)
            )),
            Some(json!(thinking_json.status.as_u16())),
            thinking_json.field("/choices/0/message/reasoning_content"),
            thinking_json.field("/choices/0/message/content"),
        ],
        [
            Some(json!(true)),
            Some(json!(200)),
            Some(json!("think")),
            Some(json!("{\"ok\":true}")),
        ]
    );
}

#[tokio::test]
async fn chat_completion_rejects_conflicting_max_tokens_and_nonzero_penalties() {
    let conflicting_limits = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "max_completion_tokens": 8
        }),
    )
    .await
    .unwrap();
    let matching_limits = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'a'), 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "max_completion_tokens": 8
        }),
    )
    .await
    .unwrap();
    let nonzero_presence = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "presence_penalty": 0.5
        }),
    )
    .await
    .unwrap();
    let nonzero_frequency = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": "hi",
            "frequency_penalty": -0.5
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            conflicting_limits.field("/error/code"),
            Some(json!(matching_limits.status.as_u16())),
            nonzero_presence.field("/error/code"),
            nonzero_frequency.field("/error/code"),
        ],
        [
            Some(json!("conflicting_max_token_limits")),
            Some(json!(200)),
            Some(json!("unsupported_penalty")),
            Some(json!("unsupported_penalty")),
        ]
    );
}

#[tokio::test]
async fn chat_completion_rejects_empty_and_excessive_stop_sequences() {
    let empty_stop = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ""
        }),
    )
    .await
    .unwrap();
    let too_many_stops = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["a", "b", "c", "d", "e"]
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            empty_stop.field("/error/code"),
            too_many_stops.field("/error/code"),
        ],
        [
            Some(json!("stop_sequence_empty")),
            Some(json!("too_many_stop_sequences")),
        ]
    );
}

#[tokio::test]
async fn completion_handles_stop_sequences_and_unencodable_text_prompt() {
    let tokens: Vec<u32> = b"abcENDdef"
        .iter()
        .copied()
        .map(u32::from)
        .chain([257])
        .collect();
    let whole_stopped = JsonResponse::post(
        scripted_byte_level_openai_api_router(tokens.clone())
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": "Hi",
            "max_tokens": 32,
            "stop": "END"
        }),
    )
    .await
    .unwrap();
    let streamed_stopped = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(tokens.clone())
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": "Hi",
            "max_tokens": 32,
            "stream": true,
            "stream_options": {"include_usage": true},
            "stop": ["END"]
        }),
    )
    .await
    .unwrap();
    let streamed_unmatched_stop = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(tokens)
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": "Hi",
            "max_tokens": 32,
            "stream": true,
            "stop": "NEVER"
        }),
    )
    .await
    .unwrap();
    let unencodable_prompt = JsonResponse::post(
        tiny_openai_api_router().await.unwrap().router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": "🚀"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            whole_stopped.field("/choices/0/text"),
            whole_stopped.field("/choices/0/finish_reason"),
            Some(json!(
                streamed_stopped.collect_string_field("/choices/0/text")
            )),
            Some(json!(
                streamed_unmatched_stop.collect_string_field("/choices/0/text")
            )),
            unencodable_prompt.field("/error/code"),
        ],
        [
            Some(json!("abc")),
            Some(json!("stop")),
            Some(json!("abc")),
            Some(json!("abcENDdef")),
            Some(json!("completion_prompt_not_encodable")),
        ]
    );
}

#[tokio::test]
async fn chat_completion_handles_tool_choice_modes_and_parallel_tool_calls() {
    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Zero-arg tool"
            }
        }
    ]);
    let tool_call_tokens: Vec<u32> = vec![260]
        .into_iter()
        .chain(
            b"\n<function=ping>\n</function>\n"
                .iter()
                .copied()
                .map(u32::from),
        )
        .chain([261, 257])
        .collect();
    let tool_choice_none = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'o'), u32::from(b'k'), 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "tools": tools,
            "tool_choice": "none"
        }),
    )
    .await
    .unwrap();
    let tool_choice_required = JsonResponse::post(
        scripted_byte_level_openai_api_router(tool_call_tokens.clone())
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "tools": tools,
            "tool_choice": "required",
            "parallel_tool_calls": false
        }),
    )
    .await
    .unwrap();
    let tool_choice_named = JsonResponse::post(
        scripted_byte_level_openai_api_router(tool_call_tokens)
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "ping"}}
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(tool_choice_none.status.as_u16())),
            tool_choice_none.field("/choices/0/message/content"),
            tool_choice_required.field("/choices/0/message/tool_calls/0/function/name"),
            tool_choice_named.field("/choices/0/message/tool_calls/0/function/name"),
        ],
        [
            Some(json!(200)),
            Some(json!("ok")),
            Some(json!("ping")),
            Some(json!("ping")),
        ]
    );
}

#[tokio::test]
async fn chat_completion_rejects_invalid_tool_choice() {
    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Zero-arg tool"
            }
        }
    ]);
    let tool_choice_unknown = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "missing"}}
        }),
    )
    .await
    .unwrap();
    let tool_choice_without_tools = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": "required"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            tool_choice_unknown.field("/error/code"),
            tool_choice_without_tools.field("/error/code"),
        ],
        [
            Some(json!("tool_choice_unknown_tool")),
            Some(json!("tool_choice_without_declared_tools")),
        ]
    );
}

#[tokio::test]
async fn thinking_with_json_response_format_validates_schema_and_handles_errors() {
    let thinking_json_object_tokens: Vec<u32> = b"plan"
        .iter()
        .copied()
        .map(u32::from)
        .chain([259])
        .chain(b"{\"a\":1}".iter().copied().map(u32::from))
        .chain([257])
        .collect();
    let thinking_json_object = JsonResponse::post(
        scripted_byte_level_openai_api_router(thinking_json_object_tokens)
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "enabled",
            "response_format": {"type": "json_object"}
        }),
    )
    .await
    .unwrap();
    let invalid_schema = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "enabled",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "bad",
                    "strict": true,
                    "schema": {"type": 123}
                }
            }
        }),
    )
    .await
    .unwrap();
    let violating_content_tokens: Vec<u32> = b"plan"
        .iter()
        .copied()
        .map(u32::from)
        .chain([259])
        .chain(b"{\"ok\":123}".iter().copied().map(u32::from))
        .chain([257])
        .collect();
    let violating_content = JsonResponse::post(
        scripted_byte_level_openai_api_router(violating_content_tokens)
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "enabled",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"]
                    }
                }
            }
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(thinking_json_object.status.as_u16())),
            thinking_json_object.field("/choices/0/message/content"),
            Some(json!(invalid_schema.status.as_u16())),
            invalid_schema.field("/error/code"),
            Some(json!(violating_content.status.as_u16())),
            violating_content.field("/error/code"),
        ],
        [
            Some(json!(200)),
            Some(json!("{\"a\":1}")),
            Some(json!(400)),
            Some(json!("json_schema_validator_not_compilable")),
            Some(json!(422)),
            Some(json!("output_violates_json_schema")),
        ]
    );
}

#[tokio::test]
async fn stop_sequences_halt_whole_generation_early_and_flush_content_before_tool_calls() {
    let stop_tokens: Vec<u32> = b"helloSTOPworld"
        .iter()
        .copied()
        .map(u32::from)
        .chain([257])
        .collect();
    let early_chat = JsonResponse::post(
        scripted_byte_level_openai_api_router(stop_tokens.clone())
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "stop": "STOP"
        }),
    )
    .await
    .unwrap();
    let unmatched_chat = JsonResponse::post(
        scripted_byte_level_openai_api_router(
            b"plan"
                .iter()
                .copied()
                .map(u32::from)
                .chain([259])
                .chain(b"ok".iter().copied().map(u32::from))
                .chain([257])
                .collect(),
        )
        .await
        .unwrap()
        .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "enabled",
            "stop": "NEVER"
        }),
    )
    .await
    .unwrap();
    let unmatched_completion = JsonResponse::post(
        scripted_byte_level_openai_api_router(stop_tokens)
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": "hi",
            "stop": "NEVER"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            early_chat.field("/choices/0/message/content"),
            early_chat.field("/usage/completion_tokens"),
            unmatched_chat.field("/choices/0/message/reasoning_content"),
            unmatched_chat.field("/choices/0/message/content"),
            unmatched_completion.field("/choices/0/text"),
        ],
        [
            Some(json!("hello")),
            Some(json!(9)),
            Some(json!("plan")),
            Some(json!("ok")),
            Some(json!("helloSTOPworld")),
        ]
    );
}

#[tokio::test]
async fn stop_sequences_with_tools_flush_held_back_content_before_tool_call() {
    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Zero-arg tool"
            }
        }
    ]);
    let tokens: Vec<u32> = b"ok!"
        .iter()
        .copied()
        .map(u32::from)
        .chain([260])
        .chain(
            b"\n<function=ping>\n</function>\n"
                .iter()
                .copied()
                .map(u32::from),
        )
        .chain([261, 257])
        .collect();
    let whole = JsonResponse::post(
        scripted_byte_level_openai_api_router(tokens.clone())
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "tools": tools,
            "stop": "STOP"
        }),
    )
    .await
    .unwrap();
    let streamed = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(tokens)
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "tools": tools,
            "stream": true,
            "stop": "STOP"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            whole.field("/choices/0/message/content"),
            whole.field("/choices/0/message/tool_calls/0/function/name"),
            Some(json!(
                streamed.collect_string_field("/choices/0/delta/content")
            )),
            Some(json!(streamed.collect_string_field(
                "/choices/0/delta/tool_calls/0/function/name"
            ))),
        ],
        [
            Some(json!("ok!")),
            Some(json!("ping")),
            Some(json!("ok!")),
            Some(json!("ping")),
        ]
    );
}

#[tokio::test]
async fn empty_tools_schema_description_streamed_thinking_schema_and_invalid_top_p() {
    let empty_tools = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'o'), u32::from(b'k'), 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "tools": []
        }),
    )
    .await
    .unwrap();
    let streamed_thinking_schema = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(
            b"plan"
                .iter()
                .copied()
                .map(u32::from)
                .chain([259])
                .chain(b"{\"ok\":true}".iter().copied().map(u32::from))
                .chain([257])
                .collect(),
        )
        .await
        .unwrap()
        .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "enabled",
            "stream": true,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status",
                    "description": "Status object",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"]
                    }
                }
            }
        }),
    )
    .await
    .unwrap();
    let invalid_top_p_at_zero_temp = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": "hi",
            "temperature": 0.0,
            "top_p": -1.0
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(empty_tools.status.as_u16())),
            Some(json!(
                streamed_thinking_schema.collect_string_field("/choices/0/delta/content")
            )),
            Some(json!(invalid_top_p_at_zero_temp.status.as_u16())),
            invalid_top_p_at_zero_temp.field("/error/code"),
        ],
        [
            Some(json!(200)),
            Some(json!("{\"ok\":true}")),
            Some(json!(400)),
            Some(json!("sampling_parameters_rejected")),
        ]
    );
}

#[tokio::test]
async fn whole_json_object_and_stop_error_paths_are_handled_cleanly() {
    let whole_json_object = JsonResponse::post(
        scripted_byte_level_openai_api_router(
            b"{\"ok\":true}"
                .iter()
                .copied()
                .map(u32::from)
                .chain([257])
                .collect(),
        )
        .await
        .unwrap()
        .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "response_format": {"type": "json_object"}
        }),
    )
    .await
    .unwrap();
    let stop_prompt_too_long = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "x".repeat(2_048)}],
            "thinking": "disabled",
            "stop": "STOP"
        }),
    )
    .await
    .unwrap();
    let stop_invalid_utf8 = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![0xFF, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "stop": "STOP"
        }),
    )
    .await
    .unwrap();
    let stop_incomplete_utf8_at_eos = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![0xF0, 0x9F, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": "disabled",
            "stop": "STOP"
        }),
    )
    .await
    .unwrap();
    let completion_incomplete_utf8_at_eos = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![0xF0, 0x9F, 257])
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": "hi"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(whole_json_object.status.as_u16())),
            whole_json_object.field("/choices/0/message/content"),
            Some(json!(stop_prompt_too_long.status.as_u16())),
            Some(json!(stop_invalid_utf8.status.as_u16())),
            Some(json!(stop_incomplete_utf8_at_eos.status.as_u16())),
            Some(json!(completion_incomplete_utf8_at_eos.status.as_u16())),
        ],
        [
            Some(json!(200)),
            Some(json!("{\"ok\":true}")),
            Some(json!(400)),
            Some(json!(422)),
            Some(json!(422)),
            Some(json!(422)),
        ]
    );
}
