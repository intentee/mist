use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_without_thinking_returns_its_content_with_log_probabilities() {
    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'}'), u32::from(b'd'), 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8,
            "temperature": 0.0,
            "logprobs": true,
            "top_logprobs": 20,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let top_logprobs_count = response
        .field("/choices/0/logprobs/content/0/top_logprobs")
        .and_then(|top_logprobs| top_logprobs.as_array().map(|entries| json!(entries.len())));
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
            top_logprobs_count,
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
            Some(json!(20)),
            Some(json!(0)),
        ]
    );
}
