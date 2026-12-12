use serde_json::json;

use mist_http_openai_tests::tiny_ascii_openai_api_router::tiny_ascii_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn conversation_with_tool_calls_the_vocabulary_cannot_encode_is_rejected() {
    let router = tiny_ascii_openai_api_router().await.unwrap().router;
    let bad_name = JsonResponse::post(
        router.clone(),
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null, "tool_calls": [{"type": "function", "id": "call_0", "function": {"name": "get_€", "arguments": "{\"days\": 1}"}}]},
                {"role": "tool", "content": "sun", "tool_call_id": "call_0"},
                {"role": "user", "content": "hi"}
            ],
            "max_completion_tokens": 8,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let bad_arguments = JsonResponse::post(
        router.clone(),
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null, "tool_calls": [{"type": "function", "id": "call_0", "function": {"name": "get_weather", "arguments": "{\"city\": \"€\"}"}}]},
                {"role": "tool", "content": "sun", "tool_call_id": "call_0"},
                {"role": "user", "content": "hi"}
            ],
            "max_completion_tokens": 8,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let bad_tool_declaration = JsonResponse::post(
        router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "get_weather", "description": "ASCII description", "parameters": {"type": "object", "properties": {}}}},
                {"type": "function", "function": {"name": "get_price", "description": "Price in €", "parameters": {"type": "object", "properties": {}}}}
            ],
            "max_completion_tokens": 8,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(bad_name.status.as_u16())),
            bad_name.field("/error/code"),
            bad_name.field("/error/param"),
            Some(json!(bad_arguments.status.as_u16())),
            bad_arguments.field("/error/code"),
            bad_arguments.field("/error/param"),
            Some(json!(bad_tool_declaration.status.as_u16())),
            bad_tool_declaration.field("/error/code"),
            bad_tool_declaration.field("/error/param"),
        ],
        [
            Some(json!(400)),
            Some(json!("chat_prompt_not_encodable")),
            Some(json!("messages[1].tool_calls[0].function.name")),
            Some(json!(400)),
            Some(json!("chat_prompt_not_encodable")),
            Some(json!("messages[1].tool_calls[0].function.arguments")),
            Some(json!(400)),
            Some(json!("chat_prompt_not_encodable")),
            Some(json!("tools[1]")),
        ]
    );
}
