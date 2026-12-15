use std::fmt::Write;
use std::net::SocketAddr;

use futures_util::future;
use serde_json::Value;
use serde_json::json;

use mist_end_to_end_check_harness::served_model::ServedModel;
use mist_end_to_end_check_macro::model_trial;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_qwen4_checkpoint_schema::constants::END_OF_TEXT_TOKEN_ID;
use mist_qwen4_checkpoint_schema::constants::IM_END_TOKEN_ID;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

fn extract_generated_token_ids(response: &SocketJsonResponse) -> Vec<u64> {
    response
        .field("/generated_tokens")
        .and_then(|value| value.as_array().cloned())
        .map_or_default(|tokens| {
            tokens
                .iter()
                .filter_map(|item| item.get("token_id").and_then(Value::as_u64))
                .collect()
        })
}

async fn post_greedy_tokens(address: SocketAddr, prompt_token_ids: &[u32]) -> Vec<u64> {
    let response = SocketJsonResponse::post(
        address,
        "/v1/generate",
        &json!({
            "prompt_token_ids": prompt_token_ids,
            "max_generated_token_count": 16,
            "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        }),
    )
    .await;
    assert!(
        matches!(&response, Ok(resp) if resp.status.is_success()),
        "greedy /v1/generate failed: {response:?}"
    );
    response
        .ok()
        .map_or_default(|resp| extract_generated_token_ids(&resp))
}

fn encode_or_assert(tokenizer: &ModelTokenizer, text: &str) -> Vec<u32> {
    let encoded = tokenizer.encode(text);
    assert!(encoded.is_ok(), "encoding failed: {encoded:?}");
    encoded.unwrap_or_default()
}

#[model_trial(fixture = Served)]
async fn served_qwen4_preserves_prefix_cache_and_batch_size_invariance(
    ServedModel {
        address,
        model_tokenizer,
        ..
    }: &ServedModel,
) {
    let long_prefix = "Deterministic aerospace telemetry calibration record for orbital guidance subsystem alpha-7 confirming nominal inertial drift compensation across three consecutive checkpoints. ".repeat(14);
    let prompt_a = encode_or_assert(
        model_tokenizer,
        &format!("{long_prefix}\nQuestion: Which subsystem is referenced? Answer briefly:"),
    );
    let prompt_b = encode_or_assert(
        model_tokenizer,
        &format!("{long_prefix}\nQuestion: How many checkpoints are mentioned? Answer briefly:"),
    );
    assert!(
        prompt_a.len() >= 256 && prompt_b.len() >= 256,
        "prefix-cache invariance prompt must exceed 256 tokens"
    );

    let cold_a = post_greedy_tokens(*address, &prompt_a).await;
    let warm_a = post_greedy_tokens(*address, &prompt_a).await;
    assert_eq!(
        cold_a, warm_a,
        "warm prefix-cached generation diverged from cold prefill"
    );

    let solo_tokens = post_greedy_tokens(*address, &prompt_b).await;
    let batch_prompts: Vec<Vec<u32>> = (0..16_usize)
        .map(|slot| {
            if slot == 0 {
                prompt_b.clone()
            } else {
                encode_or_assert(
                    model_tokenizer,
                    &format!("Independent concurrent prompt #{slot}: summarize prime number {slot} in one sentence."),
                )
            }
        })
        .collect();
    let batch_tokens = future::join_all(
        batch_prompts
            .iter()
            .map(|prompt| post_greedy_tokens(*address, prompt)),
    )
    .await;
    let batched_tokens = batch_tokens.first().cloned().unwrap_or_default();
    assert_eq!(
        solo_tokens, batched_tokens,
        "BS=1 vs BS=16 greedy outputs diverged: solo={solo_tokens:?} batched={batched_tokens:?}"
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_passes_ruler_multi_key_and_variable_tracking_battery(
    ServedModel {
        address,
        model_tokenizer,
        ..
    }: &ServedModel,
) {
    let filler = "Routine telemetry log entry confirming nominal power bus voltage and thermal dissipation within operating tolerances.\n";
    let filler_tokens = encode_or_assert(model_tokenizer, filler).len().max(1);
    for (target_tokens, secret_val, target_key) in [
        (4_096_usize, "9473812", "DELTA_77"),
        (16_384_usize, "5820419", "OMEGA_42"),
        (32_768_usize, "3196045", "SIGMA_93"),
    ] {
        let total_repeats = target_tokens.checked_div(filler_tokens).unwrap_or(0);
        let first_cut = total_repeats / 4;
        let second_cut = total_repeats / 2;
        let third_cut = (total_repeats.saturating_mul(3)) / 4;

        let mut doc = String::new();
        for index in 0..total_repeats {
            if index == first_cut {
                let _: Result<(), _> = writeln!(
                    &mut doc,
                    "KEY_ALPHA_11 = 1111111\nVAR_X0 = {secret_val}\nKEY_{target_key} = {secret_val}"
                );
            } else if index == second_cut {
                doc.push_str("KEY_BETA_22 = 2222222\nVAR_X1 = VAR_X0\n");
            } else if index == third_cut {
                doc.push_str("KEY_GAMMA_33 = 3333333\nVAR_X2 = VAR_X1\n");
            } else {
                doc.push_str(filler);
            }
        }
        let prompt = format!(
            "{doc}\nAnswer with only the exact 7-digit number for VAR_X2 (which equals KEY_{target_key}):"
        );
        let resp = SocketJsonResponse::post(
            *address,
            "/v1/chat/completions",
            &json!({
                "model": SERVED_MODEL_ID,
                "messages": [{"role": "user", "content": prompt}],
                "max_completion_tokens": 32,
                "temperature": 0.0,
                "thinking": "disabled"
            }),
        )
        .await;
        assert!(
            matches!(&resp, Ok(ok) if ok.status.is_success()),
            "RULER {target_tokens}-token request failed: {resp:?}"
        );
        let content = resp
            .ok()
            .and_then(|ok| ok.field("/choices/0/message/content"))
            .and_then(|value: Value| value.as_str().map(str::to_owned))
            .unwrap_or_default();
        println!("RULER [{target_tokens} tok] expected={secret_val} got={content:?}");
        assert!(
            content.contains(secret_val),
            "RULER {target_tokens}-token retrieval failed: expected {secret_val}, got {content:?}"
        );
    }
}
