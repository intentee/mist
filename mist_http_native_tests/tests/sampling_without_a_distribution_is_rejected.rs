use serde_json::json;

use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn sampling_without_a_distribution_is_rejected() {
    let response = JsonResponse::post(
        tiny_native_api_router().await.unwrap().router,
        "/v1/generate",
        &json!({"prompt_token_ids": [6], "max_generated_token_count": 1, "stop_token_ids": [], "sampling": {"top_k_top_p": {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "seed": 1}}, "output_constraint": "unconstrained", "log_probabilities": "omitted"}),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/kind")
        ],
        [
            Some(json!(400)),
            Some(json!("sampling_parameters_rejected"))
        ]
    );
}
