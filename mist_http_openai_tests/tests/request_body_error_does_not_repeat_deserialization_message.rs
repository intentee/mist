use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn request_body_error_does_not_repeat_deserialization_message() {
    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "thinking": "disabled",
            "unknown_extra_field": 123
        }),
    )
    .await
    .unwrap();
    let error_message = response
        .field("/error/message")
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/code"),
            Some(json!(
                error_message.matches("Failed to deserialize").count()
            )),
            Some(json!(error_message.matches("unknown field").count())),
        ],
        [
            Some(json!(400)),
            Some(json!("request_body_rejected")),
            Some(json!(1)),
            Some(json!(1)),
        ]
    );
}
