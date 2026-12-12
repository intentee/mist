use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn streamed_completion_includes_usage_when_requested() {
    let completion_response = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'o'), u32::from(b'k'), 257])
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [u32::from(b'a'), u32::from(b'b')],
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .await
    .unwrap();
    let completion_finish_index = completion_response.data.len().saturating_sub(3);
    let completion_usage_index = completion_response.data.len().saturating_sub(2);
    let omitted_response = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'o'), 257])
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [u32::from(b'a')],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": false}
        }),
    )
    .await
    .unwrap();
    let omitted_last_index = omitted_response.data.len().saturating_sub(2);

    assert_eq!(
        [
            completion_response.json_field(0, "/usage"),
            completion_response.json_field(completion_finish_index, "/usage"),
            completion_response.json_field(completion_usage_index, "/choices"),
            completion_response.json_field(completion_usage_index, "/usage/prompt_tokens"),
            completion_response.json_field(completion_usage_index, "/usage/completion_tokens"),
            completion_response.json_field(completion_usage_index, "/usage/total_tokens"),
            omitted_response.json_field(0, "/usage"),
            omitted_response.json_field(omitted_last_index, "/usage"),
        ],
        [
            Some(json!(null)),
            Some(json!(null)),
            Some(json!([])),
            Some(json!(2)),
            Some(json!(3)),
            Some(json!(5)),
            None,
            None,
        ]
    );

    let completion_rejected = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/completions",
        &json!({
            "model": tiny_served_model_id(),
            "prompt": [u32::from(b'a')],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": false,
            "stream_options": {"include_usage": true}
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(completion_rejected.status.as_u16())),
            completion_rejected.field("/error/code"),
            completion_rejected.field("/error/param"),
        ],
        [
            Some(json!(400)),
            Some(json!("stream_options_without_stream")),
            Some(json!("stream_options")),
        ]
    );
}
