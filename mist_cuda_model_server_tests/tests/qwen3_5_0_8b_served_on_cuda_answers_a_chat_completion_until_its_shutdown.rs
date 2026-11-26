use serde_json::json;

use mist_cuda_model_server_tests::served_model::ServedModel;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[tokio::test]
async fn qwen3_5_0_8b_served_on_cuda_answers_a_chat_completion_until_its_shutdown() {
    let served_model_id = Qwen3_5_0_8b::default().served_model_id();
    let served_model = ServedModel::start_published(served_model_id).await.unwrap();
    let completion = SocketJsonResponse::post(
        served_model.address,
        "/v1/chat/completions",
        &json!({
            "model": served_model_id,
            "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
            "thinking": "disabled",
            "temperature": 0.0,
            "max_completion_tokens": 16
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            completion.field("/choices/0/message/content"),
            completion.field("/choices/0/finish_reason"),
            Some(json!(served_model.shut_down().await.is_ok())),
        ],
        [
            Some(json!(" Paris")),
            Some(json!("stop")),
            Some(json!(true))
        ]
    );
}
