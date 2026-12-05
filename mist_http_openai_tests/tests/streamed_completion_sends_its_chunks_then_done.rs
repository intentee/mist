use serde_json::json;

use mist_http_openai_tests::tiny_openai_api_router::tiny_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;
use mist_http_test_client::server_sent_data::ServerSentData;

#[tokio::test]
async fn streamed_completion_sends_its_chunks_then_done() {
    let response = EventStreamResponse::post(
        tiny_openai_api_router().await.unwrap().router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [12],
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": true,
            "logprobs": 1
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            response.json_field(0, "/choices/0/text"),
            response.json_field(0, "/choices/0/logprobs/text_offset"),
            response.json_field(1, "/choices/0/text"),
            response.json_field(1, "/choices/0/logprobs/text_offset"),
            response.json_field(2, "/choices/0/finish_reason"),
            Some(json!(response.data.get(3) == Some(&ServerSentData::Done))),
            Some(json!(response.data.len())),
        ],
        [
            Some(json!(" ")),
            Some(json!([0])),
            Some(json!("q")),
            Some(json!([1])),
            Some(json!("length")),
            Some(json!(true)),
            Some(json!(4)),
        ]
    );
}
