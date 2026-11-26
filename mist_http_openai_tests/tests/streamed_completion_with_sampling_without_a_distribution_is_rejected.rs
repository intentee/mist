use serde_json::json;

use mist_http_openai_tests::tiny_openai_api_router::tiny_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn streamed_completion_with_sampling_without_a_distribution_is_rejected() {
    let response = JsonResponse::post(
        tiny_openai_api_router().await.unwrap(),
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [6],
            "max_tokens": 1,
            "temperature": 1.0,
            "top_p": 0.0,
            "top_k": 1,
            "seed": 1,
            "stream": true
        }),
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
            Some(json!("sampling_parameters_rejected"))
        ]
    );
}
