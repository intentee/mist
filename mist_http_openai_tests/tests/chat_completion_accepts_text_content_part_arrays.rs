use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_accepts_text_content_part_arrays() {
    let ok_response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![u32::from(b'o'), u32::from(b'k'), 257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "Be brief."}]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hello"},
                        {"type": "text", "text": " world"}
                    ]
                }
            ],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(ok_response.status.as_u16())),
            ok_response.field("/choices/0/message/content"),
        ],
        [Some(json!(200)), Some(json!("ok"))]
    );

    let empty_parts_response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [{"role": "user", "content": []}],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(empty_parts_response.status.as_u16())),
            empty_parts_response.field("/error/code"),
            empty_parts_response.field("/error/param"),
        ],
        [
            Some(json!(400)),
            Some(json!("empty_message_content_parts")),
            Some(json!("messages[0].content")),
        ]
    );

    let empty_assistant_parts_response = JsonResponse::post(
        scripted_byte_level_openai_api_router(vec![257])
            .await
            .unwrap()
            .router,
        "/v1/chat/completions",
        &json!({
            "model": tiny_served_model_id(),
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": []},
                {"role": "user", "content": "again"}
            ],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(empty_assistant_parts_response.status.as_u16())),
            empty_assistant_parts_response.field("/error/code"),
            empty_assistant_parts_response.field("/error/param"),
        ],
        [
            Some(json!(400)),
            Some(json!("empty_message_content_parts")),
            Some(json!("messages[1].content")),
        ]
    );
}
