use serde_json::json;

use mist_http_openai_tests::tiny_long_context_openai_api_router::tiny_long_context_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_splits_its_reasoning_from_its_content() {
    let response = JsonResponse::post(
        tiny_long_context_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8,
            "temperature": 50.0,
            "top_p": 1.0,
            "top_k": 32,
            "seed": 2,
            "thinking": "enabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            response.field("/object"),
            response.field("/choices/0/message/role"),
            response.field("/choices/0/message/reasoning_content"),
            response.field("/choices/0/message/content"),
            response.field("/choices/0/finish_reason"),
            response.field("/usage/completion_tokens"),
        ],
        [
            Some(json!("chat.completion")),
            Some(json!("assistant")),
            Some(json!("\"dnu")),
            Some(json!("\"b:")),
            Some(json!("length")),
            Some(json!(8)),
        ]
    );
}
