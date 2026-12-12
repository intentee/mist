use serde_json::json;

use mist_http_openai_tests::tiny_long_context_openai_api_router::tiny_long_context_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn conversation_assistant_message_without_content_or_tool_calls_is_rejected() {
    let router = tiny_long_context_openai_api_router().await.unwrap().router;
    let omitted = JsonResponse::post(
        router.clone(),
        "/v1/chat/completions",
        &json!({"model": tiny_served_model_id(), "messages": [{"role": "user", "content": "hi"}, {"role": "assistant"}, {"role": "user", "content": "again"}], "max_completion_tokens": 8, "temperature": 0.0, "thinking": "disabled"}),
    )
    .await
    .unwrap();
    let explicit_null = JsonResponse::post(
        router,
        "/v1/chat/completions",
        &json!({"model": tiny_served_model_id(), "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": null}, {"role": "user", "content": "again"}], "max_completion_tokens": 8, "temperature": 0.0, "thinking": "disabled"}),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(omitted.status.as_u16())),
            omitted.field("/error/code"),
            omitted.field("/error/param"),
            Some(json!(explicit_null.status.as_u16())),
            explicit_null.field("/error/code"),
            explicit_null.field("/error/param"),
        ],
        [
            Some(json!(400)),
            Some(json!("assistant_message_without_content_or_tool_calls")),
            Some(json!("messages[1]")),
            Some(json!(400)),
            Some(json!("assistant_message_without_content_or_tool_calls")),
            Some(json!("messages[1]")),
        ]
    );
}
