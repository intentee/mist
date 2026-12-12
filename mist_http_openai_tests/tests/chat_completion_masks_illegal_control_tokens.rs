use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::event_stream_response::EventStreamResponse;
use mist_http_test_client::json_response::JsonResponse;
use mist_http_test_client::server_sent_data::ServerSentData;

#[tokio::test]
async fn chat_completion_with_thinking_disabled_masks_stray_think_end_token() {
    let whole = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![259, u32::from(b'o'), u32::from(b'k'), 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "Queue overflow #57: write 40 words about oceans."}],
            "max_completion_tokens": 8,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let streamed = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![259, u32::from(b'o'), u32::from(b'k'), 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "Queue overflow #57: write 40 words about oceans."}],
            "max_completion_tokens": 8,
            "temperature": 0.0,
            "stream": true,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(whole.status.as_u16())),
            whole.field("/choices/0/finish_reason"),
            Some(json!(streamed.data.last() == Some(&ServerSentData::Done))),
        ],
        [Some(json!(200)), Some(json!("stop")), Some(json!(true)),]
    );
}

#[tokio::test]
async fn chat_completion_with_thinking_enabled_allows_one_think_end_and_masks_second() {
    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![
            u32::from(b'r'),
            259,
            259,
            u32::from(b'c'),
            257,
        ])
        .await
        .unwrap()
        .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8,
            "temperature": 0.0,
            "thinking": "enabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/choices/0/message/reasoning_content"),
            response.field("/choices/0/finish_reason"),
        ],
        [Some(json!(200)), Some(json!("r")), Some(json!("stop")),]
    );
}

#[tokio::test]
async fn chat_completion_with_logprobs_masks_stray_think_end_on_full_logit_row() {
    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![259, u32::from(b'o'), u32::from(b'k'), 257])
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
            "top_logprobs": 2,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/choices/0/finish_reason"),
        ],
        [Some(json!(200)), Some(json!("stop"))]
    );
}

#[tokio::test]
async fn chat_completion_masks_im_start_and_undeclared_tool_call_markers() {
    let im_start_response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![256, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 8,
            "temperature": 0.0,
            "thinking": "enabled"
        }),
    )
    .await
    .unwrap();
    let undeclared_tool_whole = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![260, u32::from(b'x'), 261, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 16,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();
    let undeclared_tool_streamed = EventStreamResponse::post(
        scripted_byte_level_openai_api_router(vec![260, u32::from(b'x'), 261, 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 16,
            "temperature": 0.0,
            "stream": true,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(im_start_response.status.as_u16())),
            im_start_response.field("/choices/0/finish_reason"),
            Some(json!(undeclared_tool_whole.status.as_u16())),
            undeclared_tool_whole.field("/choices/0/finish_reason"),
            undeclared_tool_whole.field("/choices/0/message/tool_calls"),
            Some(json!(
                undeclared_tool_streamed.data.last() == Some(&ServerSentData::Done)
            )),
        ],
        [
            Some(json!(200)),
            Some(json!("stop")),
            Some(json!(200)),
            Some(json!("stop")),
            None,
            Some(json!(true)),
        ]
    );
}
