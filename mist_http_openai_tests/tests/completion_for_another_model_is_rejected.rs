use serde_json::json;

use mist_http_openai_tests::tiny_openai_api_router::tiny_openai_api_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn completion_for_another_model_is_rejected() {
    let response = JsonResponse::post(
        tiny_openai_api_router().await.unwrap().router,
        "/v1/completions",
        &json!({"model": "another-model", "prompt": [12], "max_tokens": 1, "temperature": 0.0}),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/code")
        ],
        [Some(json!(404)), Some(json!("model_not_served"))]
    );
}
