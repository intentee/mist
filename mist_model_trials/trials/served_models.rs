use serde_json::json;

use mist_cuda_model_server_tests::most_probable_option_indices::most_probable_option_indices;
use mist_cuda_model_server_tests::support_ticket_decision_request::support_ticket_decision_request;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_model_trials::served_mist_process::ServedMistProcess;
use mist_model_trials_macros::model_trial;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b::Decision2Eos0_8b;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[model_trial(models = [Qwen3_5_0_8b], fixture = Served)]
async fn chat_completion_names_the_capital_of_france(
    ServedMistProcess { address, .. }: &ServedMistProcess,
) {
    let completion = SocketJsonResponse::post(
        *address,
        "/v1/chat/completions",
        &json!({
            "model": Qwen3_5_0_8b::default().served_model_id(),
            "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
            "thinking": "disabled",
            "temperature": 0.0,
            "max_completion_tokens": 16
        }),
    )
    .await;

    assert!(
        matches!(
            &completion,
            Ok(response) if [
                response.field("/choices/0/message/content"),
                response.field("/choices/0/finish_reason"),
            ] == [Some(json!(" Paris")), Some(json!("stop"))]
        ),
        "{completion:?}"
    );
}

#[model_trial(
    models = [ClefFlash, Decision2Eos0_8b, Decision2Kai0_6b, Kev0_8b],
    fixture = Served
)]
async fn decision_answers_the_support_ticket_questions(
    ServedMistProcess { address, .. }: &ServedMistProcess,
) {
    let decision =
        SocketJsonResponse::post(*address, "/v1/decide", &support_ticket_decision_request()).await;

    assert!(
        matches!(
            &decision,
            Ok(SocketJsonResponse { body, .. })
                if most_probable_option_indices(body) == Some(vec![0, 1, 2])
        ),
        "{decision:?}"
    );
}
