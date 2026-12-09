use std::net::SocketAddr;

use serde_json::json;

use mist_cuda_catalogued_model_http_server_tests::most_probable_option_indices::most_probable_option_indices;
use mist_cuda_catalogued_model_http_server_tests::served_model::ServedModel;
use mist_cuda_catalogued_model_http_server_tests::support_ticket_decision_request::support_ticket_decision_request;
use mist_end_to_end_check_macro::model_trial;
use mist_http_test_client::http_test_client_error::HttpTestClientError;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_model_variant_decision2_eos_0_8b_bf16::decision2_eos0_8b::Decision2Eos0_8b;
use mist_model_variant_decision2_eos_0_8b_nvfp4::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_model_variant_kev_27b::kev27b_nvfp4::Kev27bNvfp4;
use mist_model_variant_openjev_1_1::openjev1_1_fp4::OpenJev1_1Fp4;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_model_variant_qwen3_6_35b_a3b::qwen3_6_35b_a3b::Qwen3_6_35bA3b;
use mist_model_variant_qwen3_8_27b::qwen3_8_27b::Qwen3_8_27b;

async fn capital_of_france_completion(
    address: SocketAddr,
    served_model_id: &str,
) -> Result<SocketJsonResponse, HttpTestClientError> {
    SocketJsonResponse::post(
        address,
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
}

#[model_trial(models = [Qwen3_5_0_8b], fixture = Served)]
async fn chat_completion_names_the_capital_of_france(ServedModel { address, .. }: &ServedModel) {
    let completion =
        capital_of_france_completion(*address, Qwen3_5_0_8b::default().served_model_id()).await;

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

#[model_trial(models = [Qwen3_6_35bA3b], fixture = Served)]
async fn mixture_of_experts_chat_completion_names_the_capital_of_france(
    ServedModel { address, .. }: &ServedModel,
) {
    let completion =
        capital_of_france_completion(*address, Qwen3_6_35bA3b::default().served_model_id()).await;

    assert!(
        matches!(
            &completion,
            Ok(response) if [
                response.field("/choices/0/message/content"),
                response.field("/choices/0/finish_reason"),
            ] == [Some(json!("Paris")), Some(json!("stop"))]
        ),
        "{completion:?}"
    );
}

#[model_trial(models = [Qwen3_8_27b], fixture = Served)]
async fn qwen3_8_chat_completion_names_the_capital_of_france(
    ServedModel { address, .. }: &ServedModel,
) {
    let completion =
        capital_of_france_completion(*address, Qwen3_8_27b::default().served_model_id()).await;

    assert!(
        matches!(
            &completion,
            Ok(response) if [
                response.field("/choices/0/message/content"),
                response.field("/choices/0/finish_reason"),
            ] == [Some(json!("Paris")), Some(json!("stop"))]
        ),
        "{completion:?}"
    );
}

#[model_trial(models = [Qwen3_8_27b], fixture = Served)]
async fn qwen3_8_chat_completion_at_low_reasoning_effort_reasons_before_naming_the_capital_of_france(
    ServedModel { address, .. }: &ServedModel,
) {
    let completion = SocketJsonResponse::post(
        *address,
        "/v1/chat/completions",
        &json!({
            "model": Qwen3_8_27b::default().served_model_id(),
            "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
            "thinking": "enabled",
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_completion_tokens": 256
        }),
    )
    .await;

    assert!(
        matches!(
            &completion,
            Ok(response) if [
                response.field("/choices/0/message/reasoning_content"),
                response.field("/choices/0/message/content"),
                response.field("/choices/0/finish_reason"),
            ] == [
                Some(json!(
                    "The user is asking for the capital of France and wants a one-word answer. The capital of France is Paris.\n"
                )),
                Some(json!("\n\nParis")),
                Some(json!("stop")),
            ]
        ),
        "{completion:?}"
    );
}

#[model_trial(
    models = [
        ClefFlash,
        Decision2Eos0_8b,
        Decision2Eos0_8bNvfp4,
        Decision2Kai0_6b,
        Kev0_8b,
        Kev27bNvfp4,
        OpenJev1_1Fp4
    ],
    fixture = Served
)]
async fn decision_answers_the_support_ticket_questions(ServedModel { address, .. }: &ServedModel) {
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
