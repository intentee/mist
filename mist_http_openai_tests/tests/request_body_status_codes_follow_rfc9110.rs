use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

const OVERSIZED_BODY_BYTES: usize = 3 * 1024 * 1024;

#[tokio::test]
async fn missing_or_non_json_content_type_returns_unsupported_media_type() {
    let valid_payload = json!({
        "model": tiny_served_model_id(),
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 4,
        "temperature": 0.0,
        "thinking": "disabled"
    })
    .to_string()
    .into_bytes();

    let missing_header = JsonResponse::post_raw(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        None,
        valid_payload.clone(),
    )
    .await
    .unwrap();
    let plain_text = JsonResponse::post_raw(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/completions",
        Some("text/plain"),
        valid_payload,
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(missing_header.status.as_u16())),
            missing_header.field("/error/code"),
            missing_header.field("/error/type"),
            Some(json!(plain_text.status.as_u16())),
            plain_text.field("/error/code"),
            plain_text.field("/error/type"),
        ],
        [
            Some(json!(415)),
            Some(json!("request_body_rejected")),
            Some(json!("invalid_request_error")),
            Some(json!(415)),
            Some(json!("request_body_rejected")),
            Some(json!("invalid_request_error")),
        ]
    );
}

#[tokio::test]
async fn oversized_request_body_returns_payload_too_large() {
    let oversized_body = vec![b'a'; OVERSIZED_BODY_BYTES];

    let response = JsonResponse::post_raw(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        Some("application/json"),
        oversized_body,
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/code"),
            response.field("/error/type"),
        ],
        [
            Some(json!(413)),
            Some(json!("request_body_rejected")),
            Some(json!("invalid_request_error")),
        ]
    );
}
