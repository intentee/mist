use serde_json::json;

use mist_http_openai_tests::tiny_long_context_openai_api_router::tiny_long_context_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn json_schema_response_format_with_strict_false_is_rejected() {
    let response = JsonResponse::post(
        tiny_long_context_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({"model": tiny_served_model_id(), "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 8, "temperature": 0.0, "response_format": {"type": "json_schema", "json_schema": {"name": "letter", "schema": {"const": "a"}, "strict": false}}, "thinking": "disabled"}),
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
            Some(json!("json_schema_strict_flag_false"))
        ]
    );
}
