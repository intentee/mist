use serde_json::json;

use mist_http_openai_tests::tiny_openai_api_router::tiny_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;

#[tokio::test]
async fn streamed_completion_with_undecodable_output_ends_with_an_error() {
    let response = EventStreamResponse::post(
        tiny_openai_api_router().await.unwrap().router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [6],
            "max_tokens": 4,
            "temperature": 2.0,
            "top_p": 1.0,
            "top_k": 32,
            "seed": 22,
            "stream": true
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            response.json_field(0, "/choices/0/text"),
            response.json_field(1, "/choices/0/text"),
            response.json_field(2, "/error/code"),
            Some(json!(response.data.len())),
        ],
        [
            Some(json!("\"")),
            Some(json!("")),
            Some(json!("output_not_decodable")),
            Some(json!(3)),
        ]
    );
}
