use serde_json::json;

use mist_http_openai_tests::tiny_openai_api_router::tiny_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn completion_returns_its_text_until_the_stop_token() {
    let response = JsonResponse::post(
        tiny_openai_api_router().await.unwrap().router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [0],
            "max_tokens": 5,
            "temperature": 2.0,
            "top_p": 1.0,
            "top_k": 32,
            "seed": 1,
            "logprobs": 2
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            response.field("/object"),
            response.field("/choices/0/text"),
            response.field("/choices/0/finish_reason"),
            response.field("/choices/0/logprobs/tokens"),
            response.field("/choices/0/logprobs/text_offset"),
            response
                .field("/choices/0/logprobs/top_logprobs/0")
                .and_then(|top_logprobs| top_logprobs.as_object().map(|top| json!(top.len()))),
            response.field("/usage"),
        ],
        [
            Some(json!("text_completion")),
            Some(json!("in")),
            Some(json!("stop")),
            Some(json!(["token_id:13", "token_id:18"])),
            Some(json!([0, 1])),
            Some(json!(2)),
            Some(json!({"prompt_tokens": 1, "completion_tokens": 3, "total_tokens": 4})),
        ]
    );

    let ignored_eos = JsonResponse::post(
        tiny_openai_api_router().await.unwrap().router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [0],
            "max_tokens": 5,
            "temperature": 2.0,
            "top_p": 1.0,
            "top_k": 32,
            "seed": 1,
            "ignore_eos": true
        }),
    )
    .await
    .unwrap();
    assert_eq!(
        ignored_eos.field("/choices/0/finish_reason"),
        Some(json!("length"))
    );
    assert_eq!(
        ignored_eos.field("/usage/completion_tokens"),
        Some(json!(5))
    );
}
