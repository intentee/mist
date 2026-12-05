use serde_json::json;

use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn json_schema_output_cut_by_the_token_limit_is_rejected() {
    let response = JsonResponse::post(
        tiny_native_api_router().await.unwrap().router,
        "/v1/generate",
        &json!({
            "prompt_token_ids": [6],
            "max_generated_token_count": 2,
            "stop_token_ids": [27, 31],
            "sampling": "greedy",
            "output_constraint": {"json_schema": {"schema": {"const": "a"}}},
            "log_probabilities": "omitted"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/kind")
        ],
        [Some(json!(422)), Some(json!("output_violates_json_schema"))]
    );
}
