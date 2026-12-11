use serde_json::json;

use mist_http_openai_tests::tiny_long_context_openai_api_router::tiny_long_context_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;
use mist_http_test_client::server_sent_data::ServerSentData;

#[tokio::test]
async fn streamed_chat_completion_streams_its_reasoning_then_its_content() {
    let response = EventStreamResponse::post(
        tiny_long_context_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8,
            "temperature": 50.0,
            "top_p": 1.0,
            "top_k": 32,
            "seed": 2,
            "stream": true,
            "thinking": "enabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            response.json_field(0, "/object"),
            response.json_field(0, "/choices/0/delta/role"),
            response.json_field(1, "/choices/0/delta/reasoning_content"),
            response.json_field(4, "/choices/0/delta/reasoning_content"),
            response.json_field(5, "/choices/0/delta/content"),
            response.json_field(7, "/choices/0/delta/content"),
            response.json_field(8, "/choices/0/finish_reason"),
            Some(json!(response.data.get(9) == Some(&ServerSentData::Done))),
            Some(json!(response.data.len())),
        ],
        [
            Some(json!("chat.completion.chunk")),
            Some(json!("assistant")),
            Some(json!("\"")),
            Some(json!("u")),
            Some(json!("\"")),
            Some(json!(":")),
            Some(json!("length")),
            Some(json!(true)),
            Some(json!(10)),
        ]
    );
}
