use serde_json::json;

use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn log_probability_top_count_above_sixty_four_is_rejected() {
    let response = JsonResponse::post(
        tiny_native_api_router().await.unwrap().router,
        "/v1/generate",
        &json!({
            "prompt_token_ids": [6],
            "max_generated_token_count": 1,
            "stop_token_ids": [27, 31],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": {"included": {"top_count": 65}}
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/kind"),
        ],
        [
            Some(json!(400)),
            Some(json!("top_log_probability_count_exceeds_maximum")),
        ]
    );
}
