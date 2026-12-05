use serde_json::json;

use mist_http_openai_tests::tiny_long_context_openai_api_router::tiny_long_context_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn json_schema_chat_completion_cut_by_the_token_limit_is_rejected() {
    let response = JsonResponse::post(
        tiny_long_context_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({"model": tiny_served_model_id(), "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 2, "temperature": 0.0, "response_format": {"type": "json_schema", "json_schema": {"name": "letter", "schema": {"const": "a"}, "strict": true}}, "thinking": "disabled"}),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/code")
        ],
        [Some(json!(422)), Some(json!("output_violates_json_schema"))]
    );
}
