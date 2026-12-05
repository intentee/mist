use serde_json::json;

use mist_http_openai_tests::tiny_openai_api_router::tiny_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn completion_with_undecodable_output_is_rejected() {
    let response = JsonResponse::post(
        tiny_openai_api_router().await.unwrap().router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [25],
            "max_tokens": 3,
            "temperature": 0.0
        }),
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
            Some(json!(422)),
            Some(json!("output_not_decodable")),
            Some(json!("invalid_request_error")),
        ]
    );
}
