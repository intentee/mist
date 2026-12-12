use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_rejects_unsupported_message_content_parts() {
    let assistant_empty_parts_with_tool_call = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'o'), u32::from(b'k'), 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [],
                    "tool_calls": [{
                        "type": "function",
                        "id": "call_0",
                        "function": {"name": "ping", "arguments": "{}"}
                    }]
                },
                {"role": "tool", "content": "pong", "tool_call_id": "call_0"}
            ],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(assistant_empty_parts_with_tool_call.status.as_u16())),
            assistant_empty_parts_with_tool_call.field("/choices/0/message/content"),
        ],
        [Some(json!(200)), Some(json!("ok"))]
    );

    let unsupported_part_response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
            }],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let unsupported_message = unsupported_part_response
        .field("/error/message")
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default();

    assert_eq!(unsupported_part_response.status.as_u16(), 400);
    assert!(
        unsupported_message.contains("image_url") && unsupported_message.contains("text"),
        "expected specific unsupported content part error, got: {unsupported_message}"
    );

    let non_string_content_response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": 42}],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let non_string_message = non_string_content_response
        .field("/error/message")
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default();

    assert_eq!(non_string_content_response.status.as_u16(), 400);
    assert!(
        non_string_message.contains("a string or an array of text content parts"),
        "expected content visitor expectation message, got: {non_string_message}"
    );
}
