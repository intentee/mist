use serde_json::json;

use mist_http_openai_tests::tiny_byte_level_openai_api_router::tiny_byte_level_openai_api_router;
use mist_http_openai_tests::tiny_served_model_id::tiny_served_model_id;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn chat_completion_calls_a_declared_tool() {
    let response = JsonResponse::post(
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
