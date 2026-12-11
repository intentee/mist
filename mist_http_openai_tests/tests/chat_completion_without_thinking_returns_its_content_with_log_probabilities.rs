use serde_json::json;

use mist_http_openai_tests::tiny_long_context_openai_api_router::tiny_long_context_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_without_thinking_returns_its_content_with_log_probabilities() {
    let response = JsonResponse::post(
        tiny_long_context_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 32,
            "seed": 30,
            "logprobs": true,
            "top_logprobs": 32,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let top_logprobs_without_bytes = response
        .field("/choices/0/logprobs/content/0/top_logprobs")
        .and_then(|top_logprobs| {
            top_logprobs.as_array().map(|top_logprobs| {
                json!(
                    top_logprobs
                        .iter()
                        .filter(|top_logprob| top_logprob.get("bytes") == Some(&json!(null)))
                        .count()
                )
            })
        });

    assert_eq!(
        [
            response.field("/choices/0/message/content"),
            response.field("/choices/0/message/reasoning_content"),
            response.field("/choices/0/finish_reason"),
            response.field("/choices/0/logprobs/content/0/token"),
            response.field("/choices/0/logprobs/content/0/bytes"),
            response.field("/choices/0/logprobs/content/1/token"),
            response.field("/choices/0/logprobs/content/2"),
            top_logprobs_without_bytes,
        ],
        [
            Some(json!("}d")),
            Some(json!(null)),
            Some(json!("stop")),
            Some(json!("}")),
            Some(json!([125])),
            Some(json!("d")),
            None,
            Some(json!(1)),
        ]
    );
}
