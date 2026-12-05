use serde_json::json;

use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn greedy_generation_returns_its_tokens_and_finish_reason() {
    let response = JsonResponse::post(
        tiny_native_api_router().await.unwrap().router,
        "/v1/generate",
        &json!({
            "prompt_token_ids": [6],
            "max_generated_token_count": 2,
            "stop_token_ids": [],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/finish_reason"),
            response.field("/generated_tokens/1/log_probabilities"),
            response.field("/generated_tokens/2"),
        ],
        [
            Some(json!(200)),
            Some(json!("max_generated_token_count_reached")),
            Some(json!("omitted")),
            None
        ]
    );
}
