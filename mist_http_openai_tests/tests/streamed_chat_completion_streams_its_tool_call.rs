use serde_json::Value;
use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;
use mist_http_test_client::server_sent_data::ServerSentData;

#[tokio::test]
async fn streamed_chat_completion_streams_its_tool_call() {
    let mut scripted_token_ids = vec![260_u32];
    scripted_token_ids.extend(
        b"\n<function=w>\n<parameter=d>\n3\n</parameter>\n</function>\n"
            .iter()
            .copied()
            .map(u32::from),
    );
    scripted_token_ids.extend([261, 257]);

    let response = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(scripted_token_ids)
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "Weather?"}],
            "max_completion_tokens": 96,
            "temperature": 0.0,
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
