use serde_json::json;

use mist_http_openai_tests::tiny_ascii_openai_api_router::tiny_ascii_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_message_with_unrepresentable_characters_is_rejected() {
    let response = JsonResponse::post(
        tiny_ascii_openai_api_router().await.unwrap().router,
        "/v1/chat/completions",
        &json!({"model": tiny_served_model_id(), "messages": [{"role": "user", "content": "price: €10"}], "max_completion_tokens": 8, "temperature": 0.0, "thinking": "disabled"}),
    )
    .await
    .unwrap();
    let message = response
        .field("/error/message")
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/error/code"),
            response.field("/error/param"),
            Some(json!(message.contains("messages[0].content"))),
        ],
        [
            Some(json!(400)),
            Some(json!("chat_prompt_not_encodable")),
            Some(json!("messages[0].content")),
            Some(json!(true)),
        ]
    );
}
