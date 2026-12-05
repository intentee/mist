use serde_json::json;

use mist_http_openai_tests::tiny_openai_api_router::tiny_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn completion_sampled_from_top_k_top_p_succeeds() {
    let response = JsonResponse::post(
        tiny_openai_api_router().await.unwrap().router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [12],
            "max_tokens": 1,
            "temperature": 1.0,
            "top_p": 0.9,
            "top_k": 4,
            "seed": 7
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/usage/completion_tokens"),
        ],
        [Some(json!(200)), Some(json!(1))]
    );
}
