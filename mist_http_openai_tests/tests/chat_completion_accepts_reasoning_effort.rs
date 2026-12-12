use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_accepts_reasoning_effort() {
    for reasoning_effort in ["low", "high", "xhigh"] {
        let response = JsonResponse::post(
            scripted_byte_level_openai_api_router(vec![259, u32::from(b'o'), u32::from(b'k'), 257])
                .await
                .unwrap()
                .router,
            "/v1/chat/completions",
            &json!({
                "model": tiny_served_model_id(),
                "messages": [{"role": "user", "content": "hi"}],
                "max_completion_tokens": 4,
                "temperature": 0.0,
                "thinking": "enabled",
                "reasoning_effort": reasoning_effort
            }),
        )
        .await
        .unwrap();

        assert_eq!(response.status.as_u16(), 200);
    }
}
