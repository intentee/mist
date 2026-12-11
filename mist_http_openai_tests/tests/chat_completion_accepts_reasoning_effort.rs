use serde_json::json;

use mist_http_openai_tests::tiny_long_context_openai_api_router::tiny_long_context_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_accepts_reasoning_effort() {
    let response = JsonResponse::post(
        tiny_long_context_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 2,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 32,
            "seed": 11,
            "thinking": "enabled",
            "reasoning_effort": "medium"
        }),
    )
    .await
    .unwrap();

    assert_eq!(response.status.as_u16(), 200);
}
