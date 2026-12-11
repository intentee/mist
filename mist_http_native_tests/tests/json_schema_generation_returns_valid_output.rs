use serde_json::json;

use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn json_schema_generation_returns_valid_output() {
    let response = JsonResponse::post(
        tiny_native_api_router().await.unwrap().router,
        "/v1/generate",
        &json!({
            "prompt_token_ids": [6],
            "max_generated_token_count": 5,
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
            response.field("/finish_reason"),
            response.field("/generated_tokens/0/token_id"),
            response.field("/generated_tokens/1/token_id"),
            response.field("/generated_tokens/2/token_id"),
            response.field("/generated_tokens/3/token_id"),
        ],
        [
            Some(json!(200)),
            Some(json!("stop_token_generated")),
            Some(json!(2)),
            Some(json!(5)),
            Some(json!(2)),
            Some(json!(27))
        ]
    );
}
