use std::num::NonZeroUsize;

use serde_json::Value;
use serde_json::json;

use mist_end_to_end_check_harness::served_model::ServedModel;
use mist_end_to_end_check_macro::model_trial;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_qwen4_bf16_reference_fixture_builder::bf16_prompt_baseline::Bf16PromptBaseline;
use mist_qwen4_bf16_reference_fixture_builder::bf16_reference_fixture::Bf16ReferenceFixture;
use mist_qwen4_bf16_reference_fixture_builder::choice_log_probability::ChoiceLogProbability;
use mist_qwen4_checkpoint_schema::constants::END_OF_TEXT_TOKEN_ID;
use mist_qwen4_checkpoint_schema::constants::IM_END_TOKEN_ID;
use mist_qwen4_fidelity_metrics::paired_bootstrap_confidence_interval::PairedBootstrapConfidenceInterval;
use mist_qwen4_fidelity_metrics::top_k_log_probability_entry::TopKLogProbabilityEntry;

const BOOTSTRAP_RESAMPLES: usize = 1_000;
const BOOTSTRAP_SEED: u64 = 0x5157_454E_3400_0001;
const NEEDLE_PASSCODE: &str = "8392741";
const NIAH_TARGET_MIN_TOKENS: usize = 32_768;

const GSM8K_CASES: &[Gsm8kCase] = &[
    Gsm8kCase {
        problem: "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast every morning and bakes muffins for her friends every day with 4. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How many dollars does she make every day at the farmers' market?",
        expected_answer: 18,
    },
    Gsm8kCase {
        problem: "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
        expected_answer: 3,
    },
    Gsm8kCase {
        problem: "Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make in dollars?",
        expected_answer: 70_000,
    },
    Gsm8kCase {
        problem: "James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?",
        expected_answer: 540,
    },
    Gsm8kCase {
        problem: "Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How many dollars does he need to pay for them?",
        expected_answer: 64,
    },
    Gsm8kCase {
        problem: "Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep?",
        expected_answer: 260,
    },
    Gsm8kCase {
        problem: "A merchant wants to make a choice of purchase between 2 purchase plans: jewelry worth $5,000 or electronic gadgets worth $8,000. His financial advisor speculates that the jewelry market will go up 2.5% while the electronic gadgets market will rise 1.2% within the same month. If the merchant is looking to maximize profit at the end of this month by making a choice, how much profit in dollars would this be?",
        expected_answer: 125,
    },
    Gsm8kCase {
        problem: "Carla is downloading a 200 GB file. Normally she can download 2 GB/minute, but 40% of the way through the download, Windows forces a restart to install updates, which takes 20 minutes. Then Carla has to restart the download from the beginning. How many minutes does it take to download the file?",
        expected_answer: 160,
    },
];

fn assert_benchmark_suite_parity(
    suite_name: &str,
    reference_correct: &[bool],
    served_correct: &[bool],
    seed: u64,
) {
    let resamples = NonZeroUsize::MIN.saturating_add(BOOTSTRAP_RESAMPLES.saturating_sub(1));
    let ci = PairedBootstrapConfidenceInterval::compute(
        reference_correct,
        served_correct,
        resamples,
        seed,
    );
    assert!(ci.is_ok(), "{suite_name} bootstrap CI failed: {ci:?}");
    if let Ok(PairedBootstrapConfidenceInterval {
        reference_accuracy,
        served_accuracy,
        mean_difference,
        lower_bound_95,
        upper_bound_95,
    }) = ci
    {
        println!(
            "Tier 3 {suite_name} ({} Qs): bf16={reference_accuracy:.3}, nvfp4={served_accuracy:.3}, diff={mean_difference:+.3}, 95%CI=[{lower_bound_95:+.3}, {upper_bound_95:+.3}]",
            reference_correct.len()
        );
        assert!(
            served_accuracy >= 0.96
                && mean_difference >= -0.02
                && lower_bound_95 >= -0.04
                && upper_bound_95 >= 0.0,
            "{suite_name} fidelity regression: bf16={reference_accuracy:.3} nvfp4={served_accuracy:.3} CI=[{lower_bound_95:+.3}, {upper_bound_95:+.3}]"
        );
    }
}

fn best_choice_label(
    choices: &[ChoiceLogProbability],
    score_of: impl Fn(&ChoiceLogProbability) -> f64,
) -> Option<&str> {
    choices
        .iter()
        .max_by(|left, right| score_of(left).total_cmp(&score_of(right)))
        .map(|ChoiceLogProbability { label, .. }| label.as_str())
}

#[model_trial(fixture = Served)]
async fn served_qwen4_matches_bf16_on_arc_challenge_and_gpqa(
    ServedModel { address, .. }: &ServedModel,
) {
    let fixture_path = Bf16ReferenceFixture::default_fixture_path();
    let fixture = Bf16ReferenceFixture::read_from_path(&fixture_path);
    assert!(
        fixture.is_ok(),
        "failed to read BF16 reference fixture: {fixture:?}"
    );
    let Ok(Bf16ReferenceFixture { prompts, .. }) = fixture else {
        return;
    };

    let mut arc_ref = Vec::new();
    let mut arc_served = Vec::new();
    let mut gpqa_ref = Vec::new();
    let mut gpqa_served = Vec::new();

    for Bf16PromptBaseline {
        prompt_id,
        category,
        prompt_token_ids,
        expected_choice,
        choice_log_probabilities,
        ..
    } in &prompts
    {
        let Some(expected) = expected_choice.as_deref() else {
            continue;
        };
        let ref_best = best_choice_label(
            choice_log_probabilities,
            |&ChoiceLogProbability {
                 log_probability, ..
             }| log_probability,
        );
        let ref_ok = ref_best == Some(expected);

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
            "Tier 3 /v1/generate failed on {prompt_id}: {response:?}"
        );
        let Ok(resp) = response else {
            return;
        };
        let served_entries: Vec<TopKLogProbabilityEntry> = resp
            .field("/generated_tokens/0/log_probabilities/included/top")
            .and_then(|value| serde_json::from_value(value).ok())
            .unwrap_or_default();
        assert!(
            !served_entries.is_empty(),
            "Tier 3 missing top-k logprobs on {prompt_id}: {}",
            resp.body
        );

        let served_best = best_choice_label(
            choice_log_probabilities,
            |&ChoiceLogProbability { token_id, .. }| {
                served_entries
                    .iter()
                    .find(|&&TopKLogProbabilityEntry { token_id: tid, .. }| tid == token_id)
                    .map_or(
                        f64::NEG_INFINITY,
                        |&TopKLogProbabilityEntry {
                             log_probability, ..
                         }| log_probability,
                    )
            },
        );
        let served_ok = served_best == Some(expected);

        if category == "arc_challenge" {
            arc_ref.push(ref_ok);
            arc_served.push(served_ok);
        } else if category == "gpqa" {
            gpqa_ref.push(ref_ok);
            gpqa_served.push(served_ok);
        }
    }

    assert_benchmark_suite_parity("ARC-Challenge", &arc_ref, &arc_served, BOOTSTRAP_SEED);
    assert_benchmark_suite_parity(
        "GPQA",
        &gpqa_ref,
        &gpqa_served,
        BOOTSTRAP_SEED.wrapping_add(1),
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_solves_gsm8k_multi_step_math(
    ServedModel {
        model_id: served_model_id,
        address,
        ..
    }: &ServedModel,
) {
    let mut solved_count = 0_usize;

    for (
        index,
        &Gsm8kCase {
            problem,
            expected_answer,
        },
    ) in GSM8K_CASES.iter().enumerate()
    {
        let response = SocketJsonResponse::post(
            *address,
            "/v1/chat/completions",
            &json!({
                "model": served_model_id,
                "messages": [
                    {
                        "role": "system",
                        "content": "Solve the math word problem step by step, then call the submit_answer tool with the final integer answer."
                    },
                    {
                        "role": "user",
                        "content": problem
                    }
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "submit_answer",
                            "description": "Submit the final integer answer to the math problem.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "answer": {"type": "integer"}
                                },
                                "required": ["answer"],
                                "additionalProperties": false
                            }
                        }
                    }
                ],
                "max_completion_tokens": 768,
                "temperature": 0.0,
                "thinking": "enabled"
            }),
        )
        .await;
        assert!(
            matches!(&response, Ok(resp) if resp.status.is_success()),
            "GSM8K case {index} failed: {response:?}"
        );
        if let Ok(resp) = response {
            let fn_name = resp
                .field("/choices/0/message/tool_calls/0/function/name")
                .and_then(|value| value.as_str().map(str::to_owned));
            let answer = resp
                .field("/choices/0/message/tool_calls/0/function/arguments")
                .and_then(|value| {
                    value
                        .as_str()
                        .and_then(|args| serde_json::from_str::<Value>(args).ok())
                })
                .and_then(|parsed| parsed.get("answer").and_then(Value::as_i64));
            if fn_name.as_deref() == Some("submit_answer") && answer == Some(expected_answer) {
                solved_count = solved_count.saturating_add(1);
            } else {
                println!(
                    "GSM8K case {index} mismatch: expected={expected_answer}, fn={fn_name:?}, answer={answer:?}, body={}",
                    resp.body
                );
            }
        }
    }

    println!(
        "Tier 3 GSM8K accuracy: {solved_count}/{}",
        GSM8K_CASES.len()
    );
    assert_eq!(
        solved_count,
        GSM8K_CASES.len(),
        "GSM8K accuracy below 100%: {solved_count}/{}",
        GSM8K_CASES.len()
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_retrieves_needle_at_32k_context(
    ServedModel {
        model_id: served_model_id,
        address,
        model_tokenizer,
    }: &ServedModel,
) {
    let mut haystack = String::with_capacity(200_000);
    let mut record_index = 0_u32;
    let needle_record_index = 600_u32;

    loop {
        if record_index == needle_record_index {
            haystack.push_str("SECURITY NOTICE: The vault access code for project Orion is ");
            haystack.push_str(NEEDLE_PASSCODE);
            haystack.push_str(".\n");
        } else {
            let sector = record_index % 17;
            let temp = 18_u32.saturating_add(record_index % 11);
            let line = format!(
                "Archive log entry {record_index:05}: telemetry station sector {sector} recorded steady pressure and ambient reading {temp}C with nominal status.\n"
            );
            haystack.push_str(&line);
        }
        record_index = record_index.saturating_add(1);

        if record_index.is_multiple_of(200) {
            let token_len = model_tokenizer.encode(&haystack).map_or(0, |ids| ids.len());
            if token_len >= NIAH_TARGET_MIN_TOKENS {
                println!(
                    "Tier 3 NIAH prompt built: {token_len} tokens across {record_index} log records (needle at record {needle_record_index})"
                );
                break;
            }
        }
    }

    haystack.push_str("\nQuestion: What is the vault access code for project Orion?");

    let response = SocketJsonResponse::post(
        *address,
        "/v1/chat/completions",
        &json!({
            "model": served_model_id,
            "messages": [
                {"role": "user", "content": haystack}
            ],
            "max_completion_tokens": 32,
            "temperature": 0.0,
            "thinking": "disabled",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "vault_code",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string"}
                        },
                        "required": ["code"],
                        "additionalProperties": false
                    }
                }
            }
        }),
    )
    .await;

    assert!(
        matches!(&response, Ok(resp) if resp.status.is_success()),
        "32K NIAH request failed: {response:?}"
    );
    if let Ok(resp) = response {
        let content = resp
            .field("/choices/0/message/content")
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_default();
        let parsed: Result<Value, _> = serde_json::from_str(&content);
        assert!(
            matches!(
                &parsed,
                Ok(obj) if obj.get("code").and_then(Value::as_str) == Some(NEEDLE_PASSCODE)
            ),
            "32K NIAH needle mismatch: expected {NEEDLE_PASSCODE}, got {content:?} ({parsed:?})"
        );
    }
}

struct Gsm8kCase {
    problem: &'static str,
    expected_answer: i64,
}
