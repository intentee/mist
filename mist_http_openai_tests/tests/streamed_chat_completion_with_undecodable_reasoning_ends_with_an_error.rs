use serde_json::json;

use mist_http_openai_tests::tiny_long_context_openai_api_router::tiny_long_context_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;

#[tokio::test]
async fn streamed_chat_completion_with_undecodable_reasoning_ends_with_an_error() {
    let response = EventStreamResponse::post(
        tiny_long_context_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 4,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 32,
            "seed": 12,
            "stream": true,
            "thinking": "enabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            response.json_field(1, "/choices/0/delta/reasoning_content"),
            response.json_field(2, "/error/code"),
            Some(json!(response.data.len())),
        ],
        [
            Some(json!("m")),
            Some(json!("output_not_decodable")),
            Some(json!(3)),
        ]
    );
}
