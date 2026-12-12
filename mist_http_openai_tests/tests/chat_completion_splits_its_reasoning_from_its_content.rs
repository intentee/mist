use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_splits_its_reasoning_from_its_content() {
    let mut scripted_token_ids: Vec<u32> = b"plan".iter().copied().map(u32::from).collect();
    scripted_token_ids.push(259);
    scripted_token_ids.extend(b"ok!".iter().copied().map(u32::from));

    let response = JsonResponse::post(
        scripted_byte_level_openai_api_router(scripted_token_ids)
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
            response.field("/object"),
            response.field("/choices/0/message/role"),
            response.field("/choices/0/message/reasoning_content"),
            response.field("/choices/0/message/content"),
            response.field("/choices/0/finish_reason"),
            response.field("/usage/completion_tokens"),
        ],
        [
            Some(json!("chat.completion")),
            Some(json!("assistant")),
            Some(json!("plan")),
            Some(json!("ok!")),
            Some(json!("length")),
            Some(json!(8)),
        ]
    );
}
