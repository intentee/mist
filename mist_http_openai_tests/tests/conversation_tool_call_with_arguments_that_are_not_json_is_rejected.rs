use serde_json::json;

use mist_http_openai_tests::tiny_long_context_openai_api_router::tiny_long_context_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn conversation_tool_call_with_arguments_that_are_not_json_is_rejected() {
    let response = JsonResponse::post(
        tiny_long_context_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null, "tool_calls": [{"type": "function", "id": "call_0", "function": {"name": "get_weather", "arguments": "{"}}]}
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
            Some(json!(response.status.as_u16())),
            response.field("/error/code")
        ],
        [
            Some(json!(400)),
            Some(json!("assistant_tool_call_arguments_not_json"))
        ]
    );
}
