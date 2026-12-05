use serde_json::json;

use mist_http_openai_tests::tiny_long_context_openai_api_router::tiny_long_context_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn conversation_tool_message_without_an_awaited_tool_call_is_rejected() {
    let response = JsonResponse::post(
        tiny_long_context_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({"model": tiny_served_model_id(), "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": null, "tool_calls": [{"type": "function", "id": "call_0", "function": {"name": "get_weather", "arguments": "{\"days\": 1}"}}]}, {"role": "tool", "content": "sun", "tool_call_id": "call_0"}, {"role": "tool", "content": "rain", "tool_call_id": "call_0"}, {"role": "user", "content": "hi"}], "max_completion_tokens": 8, "temperature": 0.0, "thinking": "disabled"}),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/code")
        ],
        [
            Some(json!(400)),
            Some(json!("tool_message_without_awaited_tool_call"))
        ]
    );
}
