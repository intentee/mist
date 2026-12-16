use std::num::NonZeroUsize;

use axum::http::StatusCode;
use serde_json::json;

use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_chat_prompt_qwen::qwen_chat_prompt_renderer::QwenChatPromptRenderer;
use mist_decision_codec::decision_prompt_encoder::DecisionPromptEncoder;
use mist_decision_codec::decision_question_input::DecisionQuestionInput;
use mist_decision_codec::option_label_table::OptionLabelTable;
use mist_http_decision_tests::decision_test_server::DecisionTestServer;
use mist_http_test_client::json_response::JsonResponse;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

#[tokio::test(flavor = "current_thread")]
async fn systemone_serves_calibrated_decisions_in_all_modes_and_escalates_when_requested() {
    let opened = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path()).unwrap();
    let label_b = *opened.model_tokenizer.encode("B").unwrap().first().unwrap();
    let think_end = opened.model_tokenizer.token_id("</think>").unwrap();
    let im_end = opened.model_tokenizer.token_id("<|im_end|>").unwrap();
    let mut scripted = vec![label_b];
    scripted.extend(opened.model_tokenizer.encode("check").unwrap());
    scripted.push(think_end);
    scripted.push(label_b);
    scripted.push(im_end);

    let server = DecisionTestServer::start(scripted, NonZeroUsize::new(32).unwrap())
        .await
        .unwrap();

    let balanced_response = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "Observed latency spike on node 2.",
            "questions": [
                {
                    "criterion": "Choose action",
                    "options": ["Ignore", "Investigate"],
                    "option_scores": [0.0, 1.0]
                }
            ]
        }),
    )
    .await
    .unwrap();
    assert_eq!(balanced_response.status, StatusCode::OK);
    assert_eq!(balanced_response.field("/mode"), Some(json!("balanced")));
    assert_eq!(
        balanced_response
            .field("/decisions/0/probabilities")
            .and_then(|value| value.as_array().map(Vec::len)),
        Some(2)
    );
    assert!(
        balanced_response
            .field("/decisions/0/expected_option_score")
            .is_some_and(|value| value.is_f64())
    );
    assert_eq!(balanced_response.field("/decisions/0/escalation"), None);

    let fast_untriggered_response = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "Observed latency spike on node 2.",
            "mode": "fast",
            "escalate_below_confidence": 0.0,
            "questions": [
                {
                    "criterion": "Choose action",
                    "options": ["Ignore", "Investigate"]
                }
            ]
        }),
    )
    .await
    .unwrap();
    assert_eq!(fast_untriggered_response.status, StatusCode::OK);
    assert_eq!(
        fast_untriggered_response.field("/mode"),
        Some(json!("fast"))
    );
    assert_eq!(
        fast_untriggered_response.field("/decisions/0/escalation"),
        None
    );

    let invariant_response = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "Observed latency spike on node 2.",
            "mode": "invariant",
            "temperature": 1.5,
            "escalate_below_confidence": 0.9999,
            "questions": [
                {
                    "criterion": "Choose action",
                    "options": ["Ignore", "Investigate"]
                }
            ]
        }),
    )
    .await
    .unwrap();
    assert_eq!(invariant_response.status, StatusCode::OK);
    assert_eq!(invariant_response.field("/mode"), Some(json!("invariant")));
    assert_eq!(
        invariant_response.field("/decisions/0/escalation/selected_option"),
        Some(json!("Investigate"))
    );

    server.engine_thread.shutdown().unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn systemone_recovers_truncated_escalation_with_closing_pass() {
    let recovered_server = DecisionTestServer::start(
        vec![u32::from(b'A'), u32::from(b'x'), u32::from(b'B')],
        NonZeroUsize::MIN,
    )
    .await
    .unwrap();
    let recovered_response = JsonResponse::post(
        recovered_server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "s",
            "mode": "fast",
            "escalate_below_confidence": 0.9999,
            "questions": [
                {
                    "criterion": "Choose action",
                    "options": ["Ignore", "Investigate"]
                }
            ]
        }),
    )
    .await
    .unwrap();
    assert_eq!(recovered_response.status, StatusCode::OK);
    assert_eq!(
        recovered_response.field("/decisions/0/selected_option"),
        Some(json!("Ignore"))
    );
    assert_eq!(
        recovered_response.field("/decisions/0/escalation/selected_option_index"),
        Some(json!(1))
    );
    assert_eq!(
        recovered_response.field("/decisions/0/escalation/selected_option"),
        Some(json!("Investigate"))
    );
    assert_eq!(
        recovered_response.field("/decisions/0/escalation/reasoning"),
        Some(json!("x"))
    );
    assert_eq!(
        recovered_response.field("/decisions/0/escalation_error"),
        None
    );
    recovered_server.engine_thread.shutdown().unwrap();

    let opened = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path()).unwrap();
    let think_end = opened.model_tokenizer.token_id("</think>").unwrap();
    let think_end_truncated_server = DecisionTestServer::start(
        vec![u32::from(b'A'), u32::from(b'y'), think_end, u32::from(b'B')],
        NonZeroUsize::MIN.saturating_add(1),
    )
    .await
    .unwrap();
    let think_end_recovered = JsonResponse::post(
        think_end_truncated_server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "s",
            "mode": "fast",
            "escalate_below_confidence": 0.9999,
            "questions": [
                {
                    "criterion": "Choose action",
                    "options": ["Ignore", "Investigate"]
                }
            ]
        }),
    )
    .await
    .unwrap();
    assert_eq!(think_end_recovered.status, StatusCode::OK);
    assert_eq!(
        think_end_recovered.field("/decisions/0/selected_option"),
        Some(json!("Ignore"))
    );
    assert_eq!(
        think_end_recovered.field("/decisions/0/escalation/selected_option_index"),
        Some(json!(1))
    );
    assert_eq!(
        think_end_recovered.field("/decisions/0/escalation/selected_option"),
        Some(json!("Investigate"))
    );
    assert_eq!(
        think_end_recovered.field("/decisions/0/escalation/reasoning"),
        Some(json!("y"))
    );
    assert_eq!(
        think_end_recovered.field("/decisions/0/escalation_error"),
        None
    );
    think_end_truncated_server.engine_thread.shutdown().unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn systemone_preserves_original_decision_when_closing_pass_exceeds_context() {
    let opened = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path()).unwrap();
    let mut memo = MemoizingTokenizer::new(&opened.model_tokenizer);
    let chat_marker_token_ids = ChatMarkerTokenIds::new(&mut memo);
    let fixed_text_token_ids =
        FixedTextTokenIds::new(&QwenChatPromptRenderer.fixed_texts(), &mut memo);
    let label_table = OptionLabelTable::from_tokenizer(&opened.model_tokenizer).unwrap();
    let encoder = DecisionPromptEncoder {
        chat_prompt_renderer: QwenChatPromptRenderer,
        model_tokenizer: opened.model_tokenizer,
        chat_marker_token_ids,
        fixed_text_token_ids,
        label_table,
        tokens_per_kv_page: NonZeroUsize::MIN,
    };
    let entries = encoder.label_table.entries_for_count(2).unwrap();
    let empty_state_prompt_len = encoder
        .encode_escalation_prompt_for_entries(
            "",
            &DecisionQuestionInput {
                criterion: "Choose action".to_owned(),
                options: vec!["Ignore".to_owned(), "Investigate".to_owned()],
                option_scores: None,
            },
            entries,
        )
        .unwrap()
        .len();
    let single_remaining_context_token_state =
        "s".repeat(1_023_usize.saturating_sub(empty_state_prompt_len));
    let overflow_server =
        DecisionTestServer::start(vec![u32::from(b'A'), u32::from(b'x')], NonZeroUsize::MIN)
            .await
            .unwrap();
    let overflow_response = JsonResponse::post(
        overflow_server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": single_remaining_context_token_state,
            "mode": "fast",
            "escalate_below_confidence": 0.9999,
            "questions": [
                {
                    "criterion": "Choose action",
                    "options": ["Ignore", "Investigate"]
                }
            ]
        }),
    )
    .await
    .unwrap();
    assert_eq!(overflow_response.status, StatusCode::OK);
    assert_eq!(
        overflow_response.field("/decisions/0/selected_option_index"),
        Some(json!(0))
    );
    assert_eq!(
        overflow_response.field("/decisions/0/selected_option"),
        Some(json!("Ignore"))
    );
    assert_eq!(overflow_response.field("/decisions/0/escalation"), None);
    assert_eq!(
        overflow_response
            .field("/decisions/0/probabilities")
            .and_then(|value| value.as_array().map(Vec::len)),
        Some(2)
    );
    assert_eq!(
        overflow_response.field("/decisions/0/escalation_error/kind"),
        Some(json!("submission_rejected"))
    );
    assert!(
        overflow_response
            .field("/decisions/0/escalation_error/message")
            .is_some_and(|value| value
                .as_str()
                .is_some_and(|message| !message.trim().is_empty())),
        "expected non-empty escalation_error message: {}",
        overflow_response.body
    );
    overflow_server.engine_thread.shutdown().unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn systemone_rejects_invalid_requests_and_surfaces_backend_contract_errors() {
    let server = DecisionTestServer::start(vec![65], NonZeroUsize::new(600).unwrap())
        .await
        .unwrap();

    let unknown_model = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "wrong-model",
            "state": "s",
            "questions": [{"criterion": "c", "options": ["a", "b"]}]
        }),
    )
    .await
    .unwrap();
    assert_eq!(unknown_model.status, StatusCode::BAD_REQUEST);

    let unknown_field = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "s",
            "extra": true,
            "questions": [{"criterion": "c", "options": ["a", "b"]}]
        }),
    )
    .await
    .unwrap();
    assert_eq!(unknown_field.status, StatusCode::BAD_REQUEST);

    let bad_threshold = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "s",
            "escalate_below_confidence": 1.5,
            "questions": [{"criterion": "c", "options": ["a", "b"]}]
        }),
    )
    .await
    .unwrap();
    assert_eq!(bad_threshold.status, StatusCode::BAD_REQUEST);

    let bad_temp = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "s",
            "temperature": 0.0,
            "questions": [{"criterion": "c", "options": ["a", "b"]}]
        }),
    )
    .await
    .unwrap();
    assert_eq!(bad_temp.status, StatusCode::BAD_REQUEST);

    let wrong_media = JsonResponse::post_raw(
        server.router.clone(),
        "/v1/systemone",
        Some("text/plain"),
        b"{}".to_vec(),
    )
    .await
    .unwrap();
    assert_eq!(wrong_media.status, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    let too_large = JsonResponse::post_raw(
        server.router.clone(),
        "/v1/systemone",
        Some("application/json"),
        vec![b' '; 3 * 1024 * 1024],
    )
    .await
    .unwrap();
    assert_eq!(too_large.status, StatusCode::PAYLOAD_TOO_LARGE);

    let too_long_prompt = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "x".repeat(1_200),
            "mode": "fast",
            "questions": [{"criterion": "c", "options": ["a", "b"]}]
        }),
    )
    .await
    .unwrap();
    assert_eq!(too_long_prompt.status, StatusCode::BAD_REQUEST);

    server.engine_thread.shutdown().unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn systemone_rejects_empty_questions_and_oversized_branches_or_escalations() {
    let server = DecisionTestServer::start(vec![65], NonZeroUsize::new(600).unwrap())
        .await
        .unwrap();

    let no_questions = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "s",
            "questions": []
        }),
    )
    .await
    .unwrap();
    assert_eq!(no_questions.status, StatusCode::BAD_REQUEST);

    let second_branch_too_long = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "s",
            "mode": "fast",
            "questions": [
                {"criterion": "c", "options": ["a", "b"]},
                {"criterion": "x".repeat(1_200), "options": ["a", "b"]}
            ]
        }),
    )
    .await
    .unwrap();
    assert_eq!(second_branch_too_long.status, StatusCode::BAD_REQUEST);

    let criterion_seed_too_long = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "s",
            "mode": "balanced",
            "questions": [
                {"criterion": "c", "options": ["a", "b"]},
                {"criterion": "y".repeat(1_200), "options": ["a", "b"]}
            ]
        }),
    )
    .await
    .unwrap();
    assert_eq!(criterion_seed_too_long.status, StatusCode::BAD_REQUEST);

    let escalation_too_long = JsonResponse::post(
        server.router.clone(),
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "x".repeat(500),
            "mode": "fast",
            "escalate_below_confidence": 0.9999,
            "questions": [{"criterion": "c", "options": ["a", "b"]}]
        }),
    )
    .await
    .unwrap();
    assert_eq!(escalation_too_long.status, StatusCode::BAD_REQUEST);

    server.engine_thread.shutdown().unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn systemone_surfaces_missing_selected_logits_contract_error() {
    let faulty_server = DecisionTestServer::start_faulty().await.unwrap();
    let faulty_resp = JsonResponse::post(
        faulty_server.router,
        "/v1/systemone",
        &json!({
            "model": "qwen4-test",
            "state": "s",
            "mode": "fast",
            "questions": [{"criterion": "c", "options": ["a", "b"]}]
        }),
    )
    .await
    .unwrap();
    assert_eq!(faulty_resp.status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(faulty_server.engine_thread.shutdown().is_err());
}
