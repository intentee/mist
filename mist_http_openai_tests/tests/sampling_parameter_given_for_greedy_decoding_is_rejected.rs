use serde_json::json;

use mist_http_openai_tests::tiny_openai_api_router::tiny_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn sampling_parameter_given_for_greedy_decoding_is_rejected() {
    let response = JsonResponse::post(
        tiny_openai_api_router().await.unwrap().router,
        "/v1/completions",
        &json!({"model": tiny_served_model_id(), "prompt": [12], "max_tokens": 1, "temperature": 0.0, "seed": 7}),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/code")
        ],
        [
            Some(json!(400)),
            Some(json!("sampling_parameter_with_greedy_decoding"))
        ]
    );
}
