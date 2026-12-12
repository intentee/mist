use serde_json::json;

use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router;
use mist_http_test_client::json_response::JsonResponse;

const OVERSIZED_BODY_BYTES: usize = 3 * 1024 * 1024;

#[tokio::test]
async fn native_generate_maps_content_type_and_body_limit_rejections_to_415_and_413() {
    let valid_payload = json!({
        "prompt_token_ids": [6],
        "max_generated_token_count": 1,
        "stop_token_ids": [27, 31],
        "sampling": "greedy",
        "output_constraint": "unconstrained",
        "log_probabilities": "omitted"
    })
    .to_string()
    .into_bytes();

    let missing_header = JsonResponse::post_raw(
        tiny_native_api_router().await.unwrap().router,
        "/v1/generate",
        None,
        valid_payload.clone(),
    )
    .await
    .unwrap();
    let plain_text = JsonResponse::post_raw(
        tiny_native_api_router().await.unwrap().router,
        "/v1/generate",
        Some("text/plain"),
        valid_payload,
    )
    .await
    .unwrap();
    let oversized = JsonResponse::post_raw(
        tiny_native_api_router().await.unwrap().router,
        "/v1/generate",
        Some("application/json"),
        vec![b'a'; OVERSIZED_BODY_BYTES],
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(missing_header.status.as_u16())),
            missing_header.field("/error/kind"),
            Some(json!(plain_text.status.as_u16())),
            plain_text.field("/error/kind"),
            Some(json!(oversized.status.as_u16())),
            oversized.field("/error/kind"),
        ],
        [
            Some(json!(415)),
            Some(json!("request_body_rejected")),
            Some(json!(415)),
            Some(json!("request_body_rejected")),
            Some(json!(413)),
            Some(json!("request_body_rejected")),
        ]
    );
}
