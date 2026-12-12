use serde_json::json;

use mist_http_openai_tests::scripted_byte_level_openai_api_router::scripted_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_calls_a_declared_tool() {
    let mut scripted_token_ids = vec![260_u32];
    scripted_token_ids.extend(
        b"\n<function=w>\n<parameter=d>\n3\n</parameter>\n</function>\n"
            .iter()
            .copied()
            .map(u32::from),
    );
    scripted_token_ids.extend([261, 257]);

    let response = JsonResponse::post(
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

    assert_eq!(
        [
            response.field("/choices/0/finish_reason"),
            response.field("/choices/0/message/tool_calls"),
        ],
        [
            Some(json!("tool_calls")),
            Some(json!([{
                "type": "function",
                "id": "call_1_0",
                "function": {"name": "w", "arguments": "{\"d\":3}"}
            }])),
        ]
    );
}
