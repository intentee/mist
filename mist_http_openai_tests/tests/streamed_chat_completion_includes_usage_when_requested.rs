use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;
use mist_http_test_client::json_response::JsonResponse;
use mist_http_test_client::server_sent_data::ServerSentData;

#[tokio::test]
async fn streamed_chat_completion_includes_usage_when_requested() {
    let stop_response = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'h'), u32::from(b'i'), 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true},
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let stop_finish_index = stop_response.data.len().saturating_sub(3);
    let stop_usage_index = stop_response.data.len().saturating_sub(2);
    let stop_prompt_tokens = stop_response
        .json_field(stop_usage_index, "/usage/prompt_tokens")
        .and_then(|value| value.as_u64())
        .unwrap_or(0);

    assert_eq!(
        [
            stop_response.json_field(0, "/usage"),
            stop_response.json_field(stop_finish_index, "/usage"),
            stop_response.json_field(stop_usage_index, "/choices"),
            stop_response.json_field(stop_usage_index, "/usage/completion_tokens"),
            stop_response.json_field(stop_usage_index, "/usage/total_tokens"),
            Some(json!(
                stop_response.data.last() == Some(&ServerSentData::Done)
            )),
        ],
        [
            Some(json!(null)),
            Some(json!(null)),
            Some(json!([])),
            Some(json!(3)),
            Some(json!(stop_prompt_tokens.saturating_add(3))),
            Some(json!(true)),
        ]
    );

    let length_response = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![
            u32::from(b'a'),
            u32::from(b'b'),
            u32::from(b'c'),
        ])
        .await
        .unwrap()
        .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 2,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true},
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let length_usage_index = length_response.data.len().saturating_sub(2);

    assert_eq!(
        length_response.json_field(length_usage_index, "/usage/completion_tokens"),
        Some(json!(2))
    );
}

#[tokio::test]
async fn streamed_chat_completion_omits_usage_when_disabled_and_rejects_without_stream() {
    let omitted = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'h'), 257])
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
            "stream_options": {"include_usage": false},
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let last_json_index = omitted.data.len().saturating_sub(2);

    let rejected_default = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "stream_options": {"include_usage": true},
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let rejected_false = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "stream": false,
            "stream_options": {"include_usage": true},
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            omitted.json_field(0, "/usage"),
            omitted.json_field(last_json_index, "/usage"),
            Some(json!(rejected_default.status.as_u16())),
            rejected_default.field("/error/code"),
            rejected_default.field("/error/param"),
            Some(json!(rejected_false.status.as_u16())),
            rejected_false.field("/error/code"),
            rejected_false.field("/error/param"),
        ],
        [
            None,
            None,
            Some(json!(400)),
            Some(json!("stream_options_without_stream")),
            Some(json!("stream_options")),
            Some(json!(400)),
            Some(json!("stream_options_without_stream")),
            Some(json!("stream_options")),
        ]
    );
}
