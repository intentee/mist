use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_that_calls_a_tool_without_declared_tools_is_rejected() {
    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![260, u32::from(b'x'), 261, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 16,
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
            Some(json!(422)),
            Some(json!("generated_tool_call_without_declared_tools"))
        ]
    );
}
