use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;

#[tokio::test]
async fn streamed_chat_completion_with_undecodable_reasoning_ends_with_an_error() {
    let response = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'a'), 0xFF, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 4,
            "temperature": 0.0,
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
            Some(json!("a")),
            Some(json!("output_not_decodable")),
            Some(json!(3)),
        ]
    );
}
