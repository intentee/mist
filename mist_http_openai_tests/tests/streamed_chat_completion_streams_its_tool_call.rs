use serde_json::Value;
use serde_json::json;

use mist_http_openai_tests::tiny_byte_level_openai_api_router::tiny_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;
use mist_http_test_client::server_sent_data::ServerSentData;

#[tokio::test]
async fn streamed_chat_completion_streams_its_tool_call() {
    let response = EventStreamResponse::post(
        tiny_byte_level_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "Weather?"}],
            "max_completion_tokens": 96,
            "temperature": 2.0,
            "top_p": 1.0,
            "top_k": 272,
            "seed": 110,
            "stream": true,
            "thinking": "disabled",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "w",
                    "parameters": {
                        "type": "object",
                        "properties": {"d": {"type": "integer", "enum": [1, 2, 3]}},
                        "required": ["d"]
                    }
                }
            }]
        }),
    )
    .await
    .unwrap();
    let tool_call_deltas: Vec<Value> = response
        .data
        .iter()
        .filter_map(|server_sent_data| match server_sent_data {
            ServerSentData::Json { value } => value.pointer("/choices/0/delta/tool_calls").cloned(),
            ServerSentData::Done => None,
        })
        .collect();
    let event_count = response.data.len();

    assert_eq!(
        [
            Some(json!(tool_call_deltas)),
            response.json_field(event_count.saturating_sub(2), "/choices/0/finish_reason"),
            Some(json!(response.data.last() == Some(&ServerSentData::Done))),
        ],
        [
            Some(json!([[{
                "index": 0,
                "type": "function",
                "id": "call_1_0",
                "function": {"name": "w", "arguments": "{\"d\":3}"}
            }]])),
            Some(json!("tool_calls")),
            Some(json!(true)),
        ]
    );
}
