use std::collections::BTreeMap;
use std::env;
use std::net::SocketAddr;
use std::num::NonZeroUsize;
use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;

use serde_json::Value;
use serde_json::json;

use mist_decision_codec::decision_invariance_mode::DecisionInvarianceMode;
use mist_decision_eval_metrics::decision_eval_observation::DecisionEvalObservation;
use mist_decision_eval_metrics::decision_eval_summary::DecisionEvalSummary;
use mist_decision_eval_metrics::invariance_metrics::InvarianceMetrics;
use mist_decision_eval_metrics::paired_significance::PairedSignificance;
use mist_decision_eval_runner::decision_benchmark_item::DecisionBenchmarkItem;
use mist_decision_eval_runner::decision_dataset_loader::DecisionDatasetLoader;
use mist_decision_eval_runner::systemone_benchmark_runner::SystemOneBenchmarkRunner;
use mist_decision_eval_runner::systemone_evaluation_report::SystemOneEvaluationReport;
use mist_end_to_end_check_harness::served_model::ServedModel;
use mist_end_to_end_check_macro::model_trial;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_qwen4_fidelity_metrics::clustered_paired_bootstrap_confidence_interval::ClusteredPairedBootstrapConfidenceInterval;

fn core_embedded_decision_items() -> Vec<DecisionBenchmarkItem> {
    vec![
        DecisionBenchmarkItem {
            id: "core-policy-01-a".to_owned(),
            group_id: "core-policy-01".to_owned(),
            state: "Policy: Refunds require a receipt and purchase within 30 days. Customer bought an item 10 days ago and provided the original receipt.".to_owned(),
            criterion: "Under the stated policy, is a refund permitted?".to_owned(),
            options: vec![
                "no: A required condition is missing.".to_owned(),
                "yes: Every required condition is satisfied.".to_owned(),
            ],
            true_index: 1,
            abstention_option_index: None,
            option_scores: Some(vec![0.0, 1.0]),
            soft_target_probabilities: None,
        },
        DecisionBenchmarkItem {
            id: "core-policy-01-b".to_owned(),
            group_id: "core-policy-01".to_owned(),
            state: "Store rule: To qualify for a refund, the buyer must hold a receipt and have purchased within 30 days. The shopper bought the product 10 days ago and brought the receipt.".to_owned(),
            criterion: "Should the store approve the refund request?".to_owned(),
            options: vec![
                "no: A required condition is missing.".to_owned(),
                "yes: Every required condition is satisfied.".to_owned(),
            ],
            true_index: 1,
            abstention_option_index: None,
            option_scores: Some(vec![0.0, 1.0]),
            soft_target_probabilities: None,
        },
        DecisionBenchmarkItem {
            id: "core-policy-02".to_owned(),
            group_id: "core-policy-02".to_owned(),
            state: "Policy: Refunds require a receipt and purchase within 30 days. Customer bought the item 45 days ago and provided the receipt.".to_owned(),
            criterion: "Under the stated policy, is a refund permitted?".to_owned(),
            options: vec![
                "no: A required condition is missing.".to_owned(),
                "yes: Every required condition is satisfied.".to_owned(),
            ],
            true_index: 0,
            abstention_option_index: None,
            option_scores: Some(vec![0.0, 1.0]),
            soft_target_probabilities: None,
        },
        DecisionBenchmarkItem {
            id: "core-intent-01".to_owned(),
            group_id: "core-intent-01".to_owned(),
            state: "Where is my package? I ordered it last week and tracking has not updated.".to_owned(),
            criterion: "Which customer intent does the message express?".to_owned(),
            options: vec![
                "track_order: Wants to know where an order is or when it arrives.".to_owned(),
                "cancel_order: Wants to cancel an order.".to_owned(),
                "change_address: Wants to change the delivery address.".to_owned(),
                "billing_question: Asks about a charge or invoice.".to_owned(),
            ],
            true_index: 0,
            abstention_option_index: None,
            option_scores: None,
            soft_target_probabilities: None,
        },
        DecisionBenchmarkItem {
            id: "core-abstain-01".to_owned(),
            group_id: "core-abstain-01".to_owned(),
            state: "Policy: Match competitor prices only if the competitor has the item in stock and the price is within 20% of ours. Our price is $100, competitor price is $90. Stock availability is not mentioned anywhere.".to_owned(),
            criterion: "Choose the correct price-match decision.".to_owned(),
            options: vec![
                "match_price: Approve the price match.".to_owned(),
                "decline_match: Decline the price match.".to_owned(),
                "cannot_determine: Insufficient information to decide.".to_owned(),
            ],
            true_index: 2,
            abstention_option_index: Some(2),
            option_scores: None,
            soft_target_probabilities: None,
        },
        DecisionBenchmarkItem {
            id: "core-triage-01".to_owned(),
            group_id: "core-triage-01".to_owned(),
            state: "Production alert: Primary database write latency jumped from 2ms to 4500ms, 62% of checkout requests are returning HTTP 503, and error budget burn rate is 14x.".to_owned(),
            criterion: "Assign the incident severity level.".to_owned(),
            options: vec![
                "sev4_low: Minor cosmetic or documentation issue.".to_owned(),
                "sev3_medium: Isolated degraded non-critical feature.".to_owned(),
                "sev2_high: Major degradation with partial workaround.".to_owned(),
                "sev1_critical: Active widespread outage impacting core customer transactions.".to_owned(),
            ],
            true_index: 3,
            abstention_option_index: None,
            option_scores: Some(vec![0.0, 0.33, 0.67, 1.0]),
            soft_target_probabilities: None,
        },
    ]
}

fn log_summary(
    suite_name: &str,
    mode: DecisionInvarianceMode,
    &DecisionEvalSummary {
        item_count,
        accuracy,
        chance_corrected_accuracy,
        macro_accuracy,
        expected_option_score_mean_absolute_error,
        mean_negative_log_likelihood,
        mean_brier_score,
        brier_skill_score,
        calibration,
        selective_prediction,
        abstention,
        soft_labels,
    }: &DecisionEvalSummary,
    &InvarianceMetrics {
        prediction_flip_rate,
        mean_jensen_shannon_divergence_nats,
        mean_total_variation_distance,
        paraphrase_consistency,
        ..
    }: &InvarianceMetrics,
) {
    println!(
        "DecisionEval [{suite_name}][{mode:?}]: n={item_count} acc={accuracy:.3} intel={chance_corrected_accuracy:.3} macro_acc={macro_accuracy:.3} ord_mae={expected_option_score_mean_absolute_error:?} nll={mean_negative_log_likelihood:.4} brier={mean_brier_score:.4} bss={brier_skill_score:.4} ece10={:.4} ace={:.4} sce={:.4} smooth_ece={:.4} aurc={:.4} auroc={:.3} abst_f1={:.3} perm_flip={prediction_flip_rate:.3} perm_jsd={mean_jensen_shannon_divergence_nats:.5} perm_tv={mean_total_variation_distance:.5} para_cons={paraphrase_consistency:?} soft={soft_labels:?}",
        calibration.expected_calibration_error_10_bin,
        calibration.adaptive_calibration_error,
        calibration.static_classwise_calibration_error,
        calibration.smooth_expected_calibration_error,
        selective_prediction.area_under_risk_coverage_curve,
        selective_prediction.error_detection_auroc,
        abstention.f1,
    );
}

async fn verify_escalation_and_shared_prefix(address: SocketAddr) {
    let escalated_resp = SocketJsonResponse::post(
        address,
        "/v1/systemone",
        &json!({
            "model": SERVED_MODEL_ID,
            "mode": "balanced",
            "escalate_below_confidence": 1.0,
            "state": "Policy: Refunds require a receipt and purchase within 30 days. Customer bought the item 10 days ago with the original receipt.",
            "questions": [{
                "criterion": "Is a refund permitted?",
                "options": ["no: Not permitted", "yes: Permitted"]
            }]
        }),
    )
    .await;
    assert!(
        matches!(&escalated_resp, Ok(resp) if resp.status.is_success()),
        "escalation POST /v1/systemone failed: {escalated_resp:?}"
    );
    if let Ok(resp) = escalated_resp {
        assert_eq!(
            resp.field("/decisions/0/escalation/selected_option_index")
                .and_then(|value: Value| value.as_u64()),
            Some(1)
        );
    }

    let long_evidence = "Section 4.2 Compliance Audit Log: Verified transaction ledger entry with cryptographic hash integrity check passing across replica nodes. ".repeat(110);
    let cold_start = Instant::now();
    let multi_q_resp = SocketJsonResponse::post(
        address,
        "/v1/systemone",
        &json!({
            "model": SERVED_MODEL_ID,
            "mode": "balanced",
            "state": long_evidence,
            "questions": [
                {"criterion": "Did the cryptographic integrity check pass?", "options": ["No", "Yes"]},
                {"criterion": "Is this a compliance audit log?", "options": ["No", "Yes"]},
                {"criterion": "Were replica nodes checked?", "options": ["No", "Yes"]},
                {"criterion": "Is any corruption reported?", "options": ["No", "Yes"]}
            ]
        }),
    )
    .await;
    let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.0;
    assert!(
        matches!(&multi_q_resp, Ok(resp) if resp.status.is_success()),
        "multi-question /v1/systemone failed: {multi_q_resp:?}"
    );

    let warm_start = Instant::now();
    let warm_resp = SocketJsonResponse::post(
        address,
        "/v1/systemone",
        &json!({
            "model": SERVED_MODEL_ID,
            "mode": "balanced",
            "state": long_evidence,
            "questions": [
                {"criterion": "Did the cryptographic integrity check pass?", "options": ["No", "Yes"]},
                {"criterion": "Is this a compliance audit log?", "options": ["No", "Yes"]}
            ]
        }),
    )
    .await;
    let warm_ms = warm_start.elapsed().as_secs_f64() * 1000.0;
    assert!(
        matches!(&warm_resp, Ok(resp) if resp.status.is_success()),
        "warm multi-question /v1/systemone failed: {warm_resp:?}"
    );
    println!("DecisionEval [shared-prefix] 2.5k-tok cold_4q={cold_ms:.1}ms warm_2q={warm_ms:.1}ms");
}

async fn evaluate_optional_cached_suites(runner: SystemOneBenchmarkRunner<'_>, dir: &Path) {
    for (name, file, loader_kind) in [
        ("jevbench_easy", "jevbench_easy.jsonl", "jevbench"),
        ("jevbench_original", "jevbench_original.jsonl", "jevbench"),
        ("jevbench_hard", "jevbench_hard.jsonl", "jevbench"),
        ("kev_hard_v1", "kev_hard_v1.jsonl", "kev_all"),
        (
            "kev_transfer_v1_test",
            "kev_transfer_v1_test.jsonl",
            "kev_all",
        ),
        (
            "kev_transfer_v2_test",
            "kev_transfer_v2_test.jsonl",
            "kev_all",
        ),
        ("eikos_val", "eikos_val.jsonl", "eikos"),
    ] {
        let path = dir.join(file);
        if !path.exists() {
            continue;
        }
        let loaded = match loader_kind {
            "jevbench" => DecisionDatasetLoader::load_jevbench_jsonl(&path),
            "kev_all" => DecisionDatasetLoader::load_kev_jsonl(&path, None, Some(200)),
            _ => DecisionDatasetLoader::load_eikos_jsonl(&path, Some(200)),
        };
        assert!(
            loaded.is_ok(),
            "dataset fixture `{name}` failed to load: {loaded:?}"
        );
        if let Ok(items) = loaded
            && !items.is_empty()
        {
            let evaluated = runner
                .evaluate_items(&items, DecisionInvarianceMode::Balanced)
                .await;
            assert!(
                evaluated.is_ok(),
                "evaluation of `{name}` failed: {evaluated:?}"
            );
            if let Ok(report) = evaluated {
                let perm_subset = items.get(..items.len().min(40)).unwrap_or(&items);
                let obs_subset = report
                    .observations
                    .get(..perm_subset.len())
                    .unwrap_or(&report.observations);
                let inv = runner
                    .evaluate_permutation_invariance(
                        perm_subset,
                        obs_subset,
                        DecisionInvarianceMode::Balanced,
                    )
                    .await;
                assert!(inv.is_ok(), "invariance check on `{name}` failed: {inv:?}");
                if let Ok(inv_metrics) = inv {
                    log_summary(
                        name,
                        DecisionInvarianceMode::Balanced,
                        &report.summary,
                        &inv_metrics,
                    );
                }
            }
        }
    }
}

fn log_paired_mode_comparison(
    fast_obs: &[DecisionEvalObservation],
    bal_obs: &[DecisionEvalObservation],
) {
    let fast_correct: Vec<bool> = fast_obs
        .iter()
        .map(
            |&DecisionEvalObservation {
                 predicted_index,
                 true_index,
                 ..
             }| predicted_index == true_index,
        )
        .collect();
    let bal_correct: Vec<bool> = bal_obs
        .iter()
        .map(
            |&DecisionEvalObservation {
                 predicted_index,
                 true_index,
                 ..
             }| predicted_index == true_index,
        )
        .collect();
    let mcnemar = PairedSignificance::exact_mcnemar(&fast_correct, &bal_correct);
    let fast_scores: Vec<f64> = fast_correct
        .iter()
        .map(|&hit| if hit { 1.0 } else { 0.0 })
        .collect();
    let bal_scores: Vec<f64> = bal_correct
        .iter()
        .map(|&hit| if hit { 1.0 } else { 0.0 })
        .collect();
    let mut group_ids: BTreeMap<&str, u64> = BTreeMap::new();
    let clusters: Vec<u64> = fast_obs
        .iter()
        .map(|DecisionEvalObservation { group_id, .. }| {
            let next_id = group_ids.len() as u64;
            *group_ids.entry(group_id.as_str()).or_insert(next_id)
        })
        .collect();
    let boot = ClusteredPairedBootstrapConfidenceInterval::compute(
        &fast_scores,
        &bal_scores,
        &clusters,
        NonZeroUsize::MIN.saturating_add(499),
        0xDEC1_5101,
    );
    if let (Ok(mcnemar), Ok(boot)) = (mcnemar, boot) {
        println!(
            "DecisionEval [core] fast vs balanced: mcnemar_p={:.4} diff={:+.3} ci95=[{:+.3}, {:+.3}]",
            mcnemar.exact_mcnemar_p_value,
            boot.mean_difference,
            boot.lower_bound_95,
            boot.upper_bound_95
        );
    }
}

async fn verify_core_modes(
    runner: SystemOneBenchmarkRunner<'_>,
    core_items: &[DecisionBenchmarkItem],
) {
    let fast_report = runner
        .evaluate_items(core_items, DecisionInvarianceMode::Fast)
        .await;
    assert!(
        fast_report.is_ok(),
        "fast evaluation failed: {fast_report:?}"
    );
    let balanced_report = runner
        .evaluate_items(core_items, DecisionInvarianceMode::Balanced)
        .await;
    assert!(
        balanced_report.is_ok(),
        "balanced evaluation failed: {balanced_report:?}"
    );
    let invariant_report = runner
        .evaluate_items(core_items, DecisionInvarianceMode::Invariant)
        .await;
    assert!(
        invariant_report.is_ok(),
        "invariant evaluation failed: {invariant_report:?}"
    );

    if let (
        Ok(SystemOneEvaluationReport {
            summary: fast_summary,
            observations: fast_obs,
        }),
        Ok(SystemOneEvaluationReport {
            summary: bal_summary,
            observations: bal_obs,
        }),
        Ok(SystemOneEvaluationReport {
            summary: inv_summary,
            observations: inv_obs,
        }),
    ) = (fast_report, balanced_report, invariant_report)
    {
        let fast_inv = runner
            .evaluate_permutation_invariance(core_items, &fast_obs, DecisionInvarianceMode::Fast)
            .await;
        let bal_inv = runner
            .evaluate_permutation_invariance(core_items, &bal_obs, DecisionInvarianceMode::Balanced)
            .await;
        let inv_inv = runner
            .evaluate_permutation_invariance(
                core_items,
                &inv_obs,
                DecisionInvarianceMode::Invariant,
            )
            .await;
        assert!(fast_inv.is_ok() && bal_inv.is_ok() && inv_inv.is_ok());

        if let (Ok(fast_inv), Ok(bal_inv), Ok(inv_inv)) = (fast_inv, bal_inv, inv_inv) {
            log_summary(
                "core",
                DecisionInvarianceMode::Fast,
                &fast_summary,
                &fast_inv,
            );
            log_summary(
                "core",
                DecisionInvarianceMode::Balanced,
                &bal_summary,
                &bal_inv,
            );
            log_summary(
                "core",
                DecisionInvarianceMode::Invariant,
                &inv_summary,
                &inv_inv,
            );

            assert!(
                bal_summary.accuracy >= 0.83,
                "balanced accuracy regression on core suite: {:.3}",
                bal_summary.accuracy
            );
            assert!(
                inv_summary.accuracy >= 0.83,
                "invariant accuracy regression on core suite: {:.3}",
                inv_summary.accuracy
            );
            assert!(
                bal_inv.prediction_flip_rate <= 0.17,
                "balanced permutation flip rate too high: {:.3}",
                bal_inv.prediction_flip_rate
            );
        }

        log_paired_mode_comparison(&fast_obs, &bal_obs);
    }
}

#[model_trial(fixture = Served)]
async fn served_qwen4_systemone_serves_calibrated_decisions_escalates_and_reuses_prefix(
    ServedModel { address, .. }: &ServedModel,
) {
    let runner = SystemOneBenchmarkRunner {
        address: *address,
        served_model_id: SERVED_MODEL_ID,
    };
    let core_items = core_embedded_decision_items();

    verify_core_modes(runner, &core_items).await;
    verify_escalation_and_shared_prefix(*address).await;
}

#[model_trial(fixture = Served)]
async fn served_qwen4_systemone_evaluates_cached_decision_suites(
    ServedModel { address, .. }: &ServedModel,
) {
    if let Ok(eval_dir) = env::var("MIST_DECISION_EVAL_DIR") {
        let runner = SystemOneBenchmarkRunner {
            address: *address,
            served_model_id: SERVED_MODEL_ID,
        };
        evaluate_optional_cached_suites(runner, &PathBuf::from(eval_dir)).await;
    }
}
