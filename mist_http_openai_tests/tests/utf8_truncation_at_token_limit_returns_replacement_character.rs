use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;
use mist_http_test_client::json_response::JsonResponse;
use mist_http_test_client::server_sent_data::ServerSentData;

#[tokio::test]
async fn chat_completion_truncated_mid_utf8_returns_replacement_character() {
    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![0xF0, 0x9F, 0x9A, 0x80, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 2,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/choices/0/message/content"),
            response.field("/choices/0/finish_reason"),
        ],
        [
            Some(json!(200)),
            Some(json!("\u{FFFD}")),
            Some(json!("length")),
        ]
    );
}

#[tokio::test]
async fn chat_completion_reasoning_truncated_mid_utf8_returns_replacement_character() {
    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'x'), 0xF0, 0x9F, 0x9A, 0x80, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "thinking": "enabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/choices/0/message/reasoning_content"),
            response.field("/choices/0/message/content"),
            response.field("/choices/0/finish_reason"),
        ],
        [
            Some(json!(200)),
            Some(json!("x\u{FFFD}")),
            Some(json!("")),
            Some(json!("length")),
        ]
    );
}

#[tokio::test]
async fn streamed_chat_completion_truncated_mid_utf8_emits_replacement_and_done() {
    let response = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'a'), 0xF0, 0x9F, 0x9A, 0x80, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stream": true,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            response.json_field(1, "/choices/0/delta/content"),
            response.json_field(4, "/choices/0/delta/content"),
            response.json_field(5, "/choices/0/finish_reason"),
            Some(json!(response.data.last() == Some(&ServerSentData::Done))),
        ],
        [
            Some(json!("a")),
            Some(json!("\u{FFFD}")),
            Some(json!("length")),
            Some(json!(true)),
        ]
    );
}

#[tokio::test]
async fn streamed_chat_completion_reasoning_truncated_mid_utf8_emits_replacement_and_done() {
    let response = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![0xC3, 0xA9, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 1,
            "temperature": 0.0,
            "stream": true,
            "thinking": "enabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            response.json_field(2, "/choices/0/delta/reasoning_content"),
            response.json_field(3, "/choices/0/finish_reason"),
            Some(json!(response.data.last() == Some(&ServerSentData::Done))),
        ],
        [
            Some(json!("\u{FFFD}")),
            Some(json!("length")),
            Some(json!(true)),
        ]
    );
}

#[tokio::test]
async fn completion_truncated_mid_utf8_returns_replacement_character() {
    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![
            u32::from(b'h'),
            u32::from(b'i'),
            0xF0,
            0x9F,
            257,
        ])
        .await
        .unwrap()
        .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [u32::from(b'p')],
            "max_tokens": 3,
            "temperature": 0.0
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
        [
            Some(json!(200)),
            Some(json!("hi\u{FFFD}")),
            Some(json!("length")),
        ]
    );
}

#[tokio::test]
async fn streamed_completion_truncated_mid_utf8_emits_replacement_and_done() {
    let response = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'h'), 0xF0, 0x9F, 257])
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [u32::from(b'p')],
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": true
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            response.json_field(0, "/choices/0/text"),
            response.json_field(2, "/choices/0/text"),
            response.json_field(2, "/choices/0/finish_reason"),
            Some(json!(response.data.last() == Some(&ServerSentData::Done))),
        ],
        [
            Some(json!("h")),
            Some(json!("\u{FFFD}")),
            Some(json!("length")),
            Some(json!(true)),
        ]
    );
}

#[tokio::test]
async fn stop_token_after_incomplete_utf8_is_still_rejected() {
    let whole = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![0xC3, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let streamed = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![0xC3, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "stream": true,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(whole.status.as_u16())),
            whole.field("/error/code"),
            streamed.json_field(2, "/error/code"),
        ],
        [
            Some(json!(422)),
            Some(json!("output_not_decodable")),
            Some(json!("output_not_decodable")),
        ]
    );
}

#[tokio::test]
async fn tool_call_truncated_mid_utf8_omits_replacement_from_content() {
    let mut scripted_tokens = vec![260];

    scripted_tokens.extend(
        b"\n<function=echo>\n<parameter=text>\n"
            .iter()
            .copied()
            .map(u32::from),
    );
    scripted_tokens.push(0xF0);

    let max_tokens = scripted_tokens.len();
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo text",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"}
                },
                "required": ["text"]
            }
        }
    }]);
    let whole = JsonResponse::post(
        scripted_byte_level_openai_api_router(scripted_tokens.clone())
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "max_completion_tokens": max_tokens,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let streamed = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(scripted_tokens)
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools,
            "max_completion_tokens": max_tokens,
            "temperature": 0.0,
            "stream": true,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(whole.status.as_u16())),
            whole.field("/choices/0/message/content"),
            whole.field("/choices/0/finish_reason"),
            streamed.json_field(1, "/choices/0/finish_reason"),
            Some(json!(streamed.data.last() == Some(&ServerSentData::Done))),
        ],
        [
            Some(json!(200)),
            Some(json!("")),
            Some(json!("length")),
            Some(json!("length")),
            Some(json!(true)),
        ]
    );
}
