use serde_json::json;

use mist_end_to_end_check_harness::served_model::ServedModel;
use mist_end_to_end_check_macro::model_trial;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_qwen4_bf16_reference_fixture_builder::bf16_prompt_baseline::Bf16PromptBaseline;
use mist_qwen4_bf16_reference_fixture_builder::bf16_reference_fixture::Bf16ReferenceFixture;
use mist_qwen4_checkpoint_schema::constants::BF16_REFERENCE_COMMIT_SHA;
use mist_qwen4_checkpoint_schema::constants::END_OF_TEXT_TOKEN_ID;
use mist_qwen4_checkpoint_schema::constants::IM_END_TOKEN_ID;
use mist_qwen4_fidelity_metrics::fidelity_summary::FidelitySummary;
use mist_qwen4_fidelity_metrics::token_fidelity_observation::TokenFidelityObservation;
use mist_qwen4_fidelity_metrics::top_k_log_probability_comparison::TopKLogProbabilityComparison;
use mist_qwen4_fidelity_metrics::top_k_log_probability_entry::TopKLogProbabilityEntry;

fn assert_bf16_logit_fidelity_summary(
    open_ended_observations: &[TokenFidelityObservation],
    all_observations: &[TokenFidelityObservation],
    worst_prompt: &str,
    worst_kld: f64,
) {
    let open_summary = FidelitySummary::from_observations(open_ended_observations);
    assert!(
        open_summary.is_ok(),
        "Tier 2 open-ended summary aggregation failed: {open_summary:?}"
    );
    if let Ok(FidelitySummary {
        token_count,
        mean_kl_divergence,
        p95_kl_divergence,
        p99_kl_divergence,
        top_one_agreement_rate,
        flip_rate,
    }) = open_summary
    {
        println!(
            "Tier 2 open-ended BF16->NVFP4 fidelity ({token_count} prompts): mean_kld={mean_kl_divergence:.5}, p95_kld={p95_kl_divergence:.5}, p99_kld={p99_kl_divergence:.5}, top1_agree={top_one_agreement_rate:.4}, flip_rate={flip_rate:.4}"
        );
        assert!(
            mean_kl_divergence < 0.04,
            "Tier 2 open-ended mean KLD exceeded 0.04: mean={mean_kl_divergence:.5}"
        );
        assert!(
            p95_kl_divergence < 0.12,
            "Tier 2 open-ended p95 KLD exceeded 0.12: p95={p95_kl_divergence:.5}"
        );
        assert!(
            p99_kl_divergence < 0.14,
            "Tier 2 open-ended p99 KLD exceeded 0.14: p99={p99_kl_divergence:.5}"
        );
        assert!(
            top_one_agreement_rate >= 0.83,
            "Tier 2 open-ended Top-1 agreement below 83%: top1={top_one_agreement_rate:.4} flip={flip_rate:.4}"
        );
    }

    let full_summary = FidelitySummary::from_observations(all_observations);
    assert!(
        full_summary.is_ok(),
        "Tier 2 full summary aggregation failed: {full_summary:?}"
    );
    if let Ok(FidelitySummary {
        token_count,
        mean_kl_divergence,
        p95_kl_divergence,
        p99_kl_divergence,
        top_one_agreement_rate,
        flip_rate,
    }) = full_summary
    {
        println!(
            "Tier 2 full-suite BF16->NVFP4 fidelity ({token_count} prompts): mean_kld={mean_kl_divergence:.5}, p95_kld={p95_kl_divergence:.5}, p99_kld={p99_kl_divergence:.5}, top1_agree={top_one_agreement_rate:.4}, flip_rate={flip_rate:.4}, worst={worst_prompt}({worst_kld:.5})"
        );
        assert!(
            mean_kl_divergence < 0.085,
            "Tier 2 full-suite mean KLD exceeded 0.085: mean={mean_kl_divergence:.5} worst={worst_prompt}({worst_kld:.5})"
        );
        assert!(
            p95_kl_divergence < 0.55,
            "Tier 2 full-suite p95 KLD exceeded 0.55: p95={p95_kl_divergence:.5} worst={worst_prompt}({worst_kld:.5})"
        );
        assert!(
            p99_kl_divergence < 0.75 && worst_kld < 0.80,
            "Tier 2 full-suite tail KLD regression: p99={p99_kl_divergence:.5} worst={worst_prompt}({worst_kld:.5})"
        );
        assert!(
            top_one_agreement_rate >= 0.93 && flip_rate <= 0.07,
            "Tier 2 full-suite Top-1 agreement below 93%: top1={top_one_agreement_rate:.4} flip={flip_rate:.4}"
        );
    }
}

#[model_trial(fixture = Served)]
async fn served_qwen4_matches_official_bf16_top_k_log_probabilities(
    ServedModel { address, .. }: &ServedModel,
) {
    let fixture =
        Bf16ReferenceFixture::read_from_path(&Bf16ReferenceFixture::default_fixture_path());
    assert!(fixture.is_ok(), "failed to read BF16 fixture: {fixture:?}");
    let Ok(Bf16ReferenceFixture {
        checkpoint_commit_sha,
        prompts,
    }) = fixture
    else {
        return;
    };

    assert_eq!(checkpoint_commit_sha, BF16_REFERENCE_COMMIT_SHA);
    assert!(!prompts.is_empty(), "BF16 reference fixture has no prompts");

    let mut open_ended_observations = Vec::new();
    let mut all_observations = Vec::with_capacity(prompts.len());
    let mut worst_prompt = String::new();
    let mut worst_kld = -1.0_f64;

    for Bf16PromptBaseline {
        prompt_id,
        prompt_token_ids,
        top_k_log_probabilities,
        expected_choice,
        ..
    } in &prompts
    {
        let response = SocketJsonResponse::post(
            *address,
            "/v1/generate",
            &json!({
                "prompt_token_ids": prompt_token_ids,
                "max_generated_token_count": 1,
                "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
                "sampling": "greedy",
                "output_constraint": "unconstrained",
                "log_probabilities": { "included": { "top_count": 64 } }
            }),
        )
        .await;
        assert!(
            matches!(&response, Ok(resp) if resp.status.is_success()),
            "Tier 2 /v1/generate failed on {prompt_id}: {response:?}"
        );
        let served_entries: Vec<TopKLogProbabilityEntry> = response
            .ok()
            .and_then(|resp| resp.field("/generated_tokens/0/log_probabilities/included/top"))
            .and_then(|value| serde_json::from_value(value).ok())
            .unwrap_or_default();
        assert!(
            !served_entries.is_empty(),
            "Tier 2 missing top-k log_probabilities on {prompt_id}"
        );

        let obs = TopKLogProbabilityComparison::compute_from_top_k(
            top_k_log_probabilities,
            &served_entries,
        );
        assert!(
            obs.is_ok(),
            "Tier 2 comparison failed on {prompt_id}: {obs:?}"
        );
        if let Ok(observation) = obs {
            if observation.kl_divergence > 0.05 || !observation.top_one_agreed {
                println!(
                    "Tier 2 outlier {prompt_id}: kld={:.5}, ref_top1={}, served_top1={}",
                    observation.kl_divergence,
                    observation.reference_top_one_token_id,
                    observation.served_top_one_token_id
                );
            }
            if observation.kl_divergence > worst_kld {
                worst_kld = observation.kl_divergence;
                worst_prompt.clone_from(prompt_id);
            }
            if expected_choice.is_none() {
                open_ended_observations.push(observation);
            }
            all_observations.push(observation);
        }
    }

    assert_bf16_logit_fidelity_summary(
        &open_ended_observations,
        &all_observations,
        &worst_prompt,
        worst_kld,
    );
}
