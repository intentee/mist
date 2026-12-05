use serde_json::json;

use mist_http_native_tests::tiny_native_api_router::tiny_native_api_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn generation_sampled_from_top_k_top_p_with_log_probabilities_succeeds() {
    let response = JsonResponse::post(
        tiny_native_api_router().await.unwrap().router,
        "/v1/generate",
        &json!({
            "prompt_token_ids": [6],
            "max_generated_token_count": 1,
            "stop_token_ids": [],
            "sampling": {"top_k_top_p": {"temperature": 1.0, "top_k": 4, "top_p": 0.9, "seed": 7}},
            "output_constraint": {"lark": {"source": "start: \"a\" | \"b\""}},
            "log_probabilities": {"included": {"top_count": 2}}
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response
                .field("/generated_tokens/0/log_probabilities/included/top/1/token_id")
                .map(|_| json!("present")),
            response.field("/generated_tokens/0/log_probabilities/included/top/2"),
        ],
        [Some(json!(200)), Some(json!("present")), None]
    );
}
