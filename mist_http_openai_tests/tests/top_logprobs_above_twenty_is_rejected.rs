use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_top_logprobs_above_twenty_is_rejected() {
    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'a'), 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 2,
            "temperature": 0.0,
            "thinking": "disabled",
            "logprobs": true,
            "top_logprobs": 21
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/code"),
            response.field("/error/param"),
        ],
        [
            Some(json!(400)),
            Some(json!("top_logprobs_exceeds_maximum")),
            Some(json!("top_logprobs")),
        ]
    );
}

#[tokio::test]
async fn completion_logprobs_above_twenty_is_rejected() {
    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'a'), 257])
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [u32::from(b'p')],
            "max_tokens": 2,
            "temperature": 0.0,
            "logprobs": 21
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/code"),
            response.field("/error/param"),
        ],
        [
            Some(json!(400)),
            Some(json!("top_logprobs_exceeds_maximum")),
            Some(json!("logprobs")),
        ]
    );
}
