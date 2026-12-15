use std::num::NonZeroUsize;

use axum::http::StatusCode;
use serde_json::json;

use mist_http_decision_tests::decision_test_server::DecisionTestServer;
use mist_http_test_client::json_response::JsonResponse;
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
async fn systemone_returns_internal_error_when_escalation_truncates_before_label() {
    let truncated_server =
        DecisionTestServer::start(vec![u32::from(b'x'), 0xC3], NonZeroUsize::new(2).unwrap())
            .await
            .unwrap();
    let truncated_response = JsonResponse::post(
        truncated_server.router.clone(),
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
    assert_eq!(truncated_response.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        truncated_response.field("/error/kind"),
        Some(json!("escalated_option_label_invalid"))
    );
    truncated_server.engine_thread.shutdown().unwrap();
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
