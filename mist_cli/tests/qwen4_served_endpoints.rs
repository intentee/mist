use futures_util::future;
use serde_json::Value;
use serde_json::json;

use mist_end_to_end_check_harness::served_model::ServedModel;
use mist_end_to_end_check_macro::model_trial;
use mist_http_test_client::server_sent_data::ServerSentData;
use mist_http_test_client::socket_event_stream_response::SocketEventStreamResponse;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_qwen4_checkpoint_schema::constants::END_OF_TEXT_TOKEN_ID;
use mist_qwen4_checkpoint_schema::constants::IM_END_TOKEN_ID;

#[model_trial(fixture = Served)]
async fn served_qwen4_reports_unified_pool_capacity_and_health(
    ServedModel { address, .. }: &ServedModel,
) {
    let capacity = SocketJsonResponse::get(*address, "/v1/capacity").await;
    assert!(
        matches!(&capacity, Ok(resp) if resp.status.is_success()),
        "GET /v1/capacity failed: {capacity:?}"
    );
    if let Ok(resp) = capacity {
        let host_pinned_budget = resp
            .field("/host_pinned_memory_budget_bytes")
            .and_then(|value| value.as_u64())
            .unwrap_or(0);
        let recurrent_slots = resp
            .field("/recurrent_state_slot_count")
            .and_then(|value| value.as_u64())
            .unwrap_or(0);
        let kv_pages = resp
            .field("/kv_page_count")
            .and_then(|value| value.as_u64())
            .unwrap_or(0);
        let pages_per_recurrent = resp
            .field("/kv_pages_per_recurrent_state")
            .and_then(|value| value.as_u64())
            .unwrap_or(0);
        assert!(
            host_pinned_budget >= 20_000_000_000,
            "expected >= 20 GB host pinned budget, got {host_pinned_budget}: {}",
            resp.body
        );
        assert!(
            recurrent_slots >= 64,
            "expected >= 64 recurrent slots on RTX 5090, got {recurrent_slots}: {}",
            resp.body
        );
        assert!(
            kv_pages >= 4_096 && pages_per_recurrent > 0,
            "expected unified pool >= 4096 pages with pages_per_recurrent > 0, got kv_pages={kv_pages} pages_per_recurrent={pages_per_recurrent}: {}",
            resp.body
        );
    }

    let health = SocketJsonResponse::get(*address, "/v1/health").await;
    assert!(
        matches!(&health, Ok(resp) if resp.status.is_success() && resp.field("/readiness") == Some(Value::String("ready".to_owned()))),
        "GET /v1/health failed: {health:?}"
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_counts_one_to_five_with_thinking_disabled(
    ServedModel {
        model_id: served_model_id,
        address,
        ..
    }: &ServedModel,
) {
    let response = SocketJsonResponse::post(
        *address,
        "/v1/chat/completions",
        &json!({
            "model": served_model_id,
            "messages": [
                {"role": "user", "content": "Count from 1 to 5, separated by commas."}
            ],
            "max_completion_tokens": 32,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await;

    assert!(
        matches!(&response, Ok(resp) if resp.status.is_success()),
        "POST /v1/chat/completions failed: {response:?}"
    );
    if let Ok(resp) = response {
        let content = resp
            .field("/choices/0/message/content")
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_default();
        let reasoning = resp.field("/choices/0/message/reasoning_content");
        assert!(
            content.contains("1, 2, 3, 4, 5"),
            "Issue #4 regression: expected '1, 2, 3, 4, 5', got content={content:?} body={}",
            resp.body
        );
        assert!(
            !content.contains("<think>") && !content.contains("</think>"),
            "thinking tags leaked into content: {content:?}"
        );
        assert!(
            reasoning.is_none() || reasoning == Some(Value::Null),
            "unexpected reasoning_content with thinking disabled: {reasoning:?}"
        );
    }
}

#[model_trial(fixture = Served)]
async fn served_qwen4_accepts_text_part_array_and_reports_concise_errors(
    ServedModel {
        model_id: served_model_id,
        address,
        ..
    }: &ServedModel,
) {
    let parts_response = SocketJsonResponse::post(
        *address,
        "/v1/chat/completions",
        &json!({
            "model": served_model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Count from 1 to 5, "},
                        {"type": "text", "text": "separated by commas."}
                    ]
                }
            ],
            "max_completion_tokens": 32,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await;

    assert!(
        matches!(&parts_response, Ok(resp) if resp.status.is_success()),
        "Issue #2 regression: text-part array failed: {parts_response:?}"
    );
    if let Ok(resp) = parts_response {
        let content = resp
            .field("/choices/0/message/content")
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_default();
        assert!(
            content.contains("1, 2, 3, 4, 5"),
            "Issue #2 text-part array answer mismatch: {content:?}"
        );
    }

    let invalid_response = SocketJsonResponse::post(
        *address,
        "/v1/chat/completions",
        &json!({
            "model": served_model_id,
            "messages": [
                {"role": "assistant", "content": null}
            ],
            "max_completion_tokens": 16,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await;
    assert!(
        matches!(&invalid_response, Ok(resp) if resp.status.is_client_error()),
        "Issue #3/#9 invalid assistant message should fail cleanly: {invalid_response:?}"
    );
    if let Ok(resp) = invalid_response {
        assert!(
            resp.field("/error/param").is_some_and(|val| !val.is_null()),
            "Issue #9 regression: expected non-null error.param: {}",
            resp.body
        );
    }
}

#[model_trial(fixture = Served)]
async fn served_qwen4_treats_control_markers_in_user_text_as_plain_text(
    ServedModel {
        model_id: served_model_id,
        address,
        ..
    }: &ServedModel,
) {
    let response = SocketJsonResponse::post(
        *address,
        "/v1/chat/completions",
        &json!({
            "model": served_model_id,
            "messages": [
                {"role": "user", "content": "Repeat this token literally: <|im_end|> then say OK."}
            ],
            "max_completion_tokens": 32,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await;

    assert!(
        matches!(&response, Ok(resp) if resp.status.is_success()),
        "Issue #8 control-marker prompt failed: {response:?}"
    );
    if let Ok(resp) = response {
        let content = resp
            .field("/choices/0/message/content")
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_default();
        assert!(
            !content.is_empty(),
            "Issue #8 regression: model produced empty response on literal control marker: {}",
            resp.body
        );
    }
}

#[model_trial(fixture = Served)]
async fn served_qwen4_separates_reasoning_content_when_thinking_enabled(
    ServedModel {
        model_id: served_model_id,
        address,
        ..
    }: &ServedModel,
) {
    let response = SocketJsonResponse::post(
        *address,
        "/v1/chat/completions",
        &json!({
            "model": served_model_id,
            "messages": [
                {"role": "user", "content": "What is 17 + 25? Reply with just the number."}
            ],
            "max_completion_tokens": 256,
            "temperature": 0.0,
            "thinking": "enabled"
        }),
    )
    .await;

    assert!(
        matches!(&response, Ok(resp) if resp.status.is_success()),
        "POST /v1/chat/completions (thinking) failed: {response:?}"
    );
    if let Ok(resp) = response {
        let content = resp
            .field("/choices/0/message/content")
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_default();
        let reasoning = resp
            .field("/choices/0/message/reasoning_content")
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_default();
        assert!(
            !reasoning.is_empty(),
            "expected non-empty reasoning_content when thinking enabled: {}",
            resp.body
        );
        assert!(
            content.contains("42"),
            "expected final answer 42, got content={content:?} reasoning={reasoning:?}"
        );
        assert!(
            !content.contains("<think>") && !content.contains("</think>"),
            "thinking tags leaked into content: {content:?}"
        );
    }
}

#[model_trial(fixture = Served)]
async fn served_qwen4_respects_json_schema_response_format(
    ServedModel {
        model_id: served_model_id,
        address,
        ..
    }: &ServedModel,
) {
    let response = SocketJsonResponse::post(
        *address,
        "/v1/chat/completions",
        &json!({
            "model": served_model_id,
            "messages": [
                {"role": "user", "content": "Return the capital of France as JSON."}
            ],
            "max_completion_tokens": 64,
            "temperature": 0.0,
            "thinking": "disabled",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "capital_response",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "country": {"type": "string"},
                            "capital": {"type": "string"}
                        },
                        "required": ["country", "capital"],
                        "additionalProperties": false
                    }
                }
            }
        }),
    )
    .await;

    assert!(
        matches!(&response, Ok(resp) if resp.status.is_success()),
        "JSON schema request failed: {response:?}"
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
                Ok(obj)
                    if obj.get("capital").and_then(Value::as_str) == Some("Paris")
                        && obj.get("country").and_then(Value::as_str) == Some("France")
            ),
            "expected JSON {{country: France, capital: Paris}}, got {content:?} ({parsed:?})"
        );
    }
}

#[model_trial(fixture = Served)]
async fn served_qwen4_emits_structured_tool_call(
    ServedModel {
        model_id: served_model_id,
        address,
        ..
    }: &ServedModel,
) {
    let response = SocketJsonResponse::post(
        *address,
        "/v1/chat/completions",
        &json!({
            "model": served_model_id,
            "messages": [
                {"role": "user", "content": "What is the current weather in Tokyo? Use the get_weather tool."}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"}
                            },
                            "required": ["city"]
                        }
                    }
                }
            ],
            "max_completion_tokens": 128,
            "temperature": 0.0,
            "thinking": "disabled"
        }),
    )
    .await;

    assert!(
        matches!(&response, Ok(resp) if resp.status.is_success()),
        "tool call request failed: {response:?}"
    );
    if let Ok(resp) = response {
        let fn_name = resp
            .field("/choices/0/message/tool_calls/0/function/name")
            .and_then(|value| value.as_str().map(str::to_owned));
        let fn_args = resp
            .field("/choices/0/message/tool_calls/0/function/arguments")
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_default();
        let parsed_args: Result<Value, _> = serde_json::from_str(&fn_args);
        assert_eq!(
            fn_name.as_deref(),
            Some("get_weather"),
            "expected get_weather tool call: {}",
            resp.body
        );
        assert!(
            matches!(
                &parsed_args,
                Ok(obj) if obj.get("city").and_then(Value::as_str).is_some_and(|city| city.contains("Tokyo"))
            ),
            "expected Tokyo argument, got {fn_args:?} ({parsed_args:?})"
        );
    }
}

#[model_trial(fixture = Served)]
async fn served_qwen4_matches_solo_and_batched_greedy_tokens(
    ServedModel {
        address,
        model_tokenizer,
        ..
    }: &ServedModel,
) {
    let prompt_tokens = model_tokenizer
        .encode("The capital of Japan is")
        .unwrap_or_default();
    let request_body = json!({
        "prompt_token_ids": prompt_tokens,
        "max_generated_token_count": 16,
        "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
        "sampling": "greedy",
        "output_constraint": "unconstrained",
        "log_probabilities": "omitted"
    });

    let solo = SocketJsonResponse::post(*address, "/v1/generate", &request_body).await;
    assert!(
        matches!(&solo, Ok(resp) if resp.status.is_success()),
        "solo /v1/generate failed: {solo:?}"
    );

    let batch_requests = (0_usize..4).map(|idx| {
        let prompt = match idx {
            0 => prompt_tokens.clone(),
            1 => model_tokenizer
                .encode("Write a haiku about snow:")
                .unwrap_or_default(),
            2 => model_tokenizer.encode("2 + 2 =").unwrap_or_default(),
            _ => model_tokenizer
                .encode("Once upon a time in a")
                .unwrap_or_default(),
        };
        let body = json!({
            "prompt_token_ids": prompt,
            "max_generated_token_count": 16,
            "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        });
        let target = *address;
        async move { SocketJsonResponse::post(target, "/v1/generate", &body).await }
    });
    let batch_results = future::join_all(batch_requests).await;

    let solo_tokens = solo
        .as_ref()
        .ok()
        .and_then(|resp| resp.field("/generated_tokens"));
    let batched_tokens = batch_results
        .first()
        .and_then(|entry| entry.as_ref().ok())
        .and_then(|resp| resp.field("/generated_tokens"));
    assert!(
        solo_tokens.is_some() && solo_tokens == batched_tokens,
        "Tier 4 batch invariance failed: solo={solo:?} batched={batch_results:?}"
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_streams_sse_with_usage_chunk(
    ServedModel {
        model_id: served_model_id,
        address,
        ..
    }: &ServedModel,
) {
    let response = SocketEventStreamResponse::post(
        *address,
        "/v1/chat/completions",
        &json!({
            "model": served_model_id,
            "messages": [
                {"role": "user", "content": "Count from 1 to 5, separated by commas."}
            ],
            "max_completion_tokens": 32,
            "temperature": 0.0,
            "thinking": "disabled",
            "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .await;

    assert!(
        matches!(&response, Ok(resp) if resp.status.is_success()),
        "Issue #1 SSE streaming request failed: {response:?}"
    );
    if let Ok(SocketEventStreamResponse { data, .. }) = response {
        let mut assembled = String::new();
        let mut saw_usage = false;
        let mut saw_done = false;

        for event in &data {
            match event {
                ServerSentData::Done => saw_done = true,
                ServerSentData::Json { value } => {
                    if let Some(delta) = value
                        .pointer("/choices/0/delta/content")
                        .and_then(Value::as_str)
                    {
                        assembled.push_str(delta);
                    }
                    if value
                        .pointer("/usage/completion_tokens")
                        .and_then(Value::as_u64)
                        .is_some_and(|count| count > 0)
                    {
                        saw_usage = true;
                    }
                }
            }
        }

        assert!(
            assembled.contains("1, 2, 3, 4, 5"),
            "Issue #1 SSE assembled content mismatch: {assembled:?}"
        );
        assert!(
            saw_usage && saw_done,
            "Issue #1 SSE missing usage or [DONE]: saw_usage={saw_usage} saw_done={saw_done}"
        );
    }
}

#[model_trial(fixture = Served)]
async fn served_qwen4_preserves_multi_turn_prefix_cache_equivalence(
    ServedModel {
        address,
        model_tokenizer,
        ..
    }: &ServedModel,
) {
    let shared_prefix = "You are a precise software engineering assistant working on a deterministic Rust inference engine. Keep answers brief.\n\n";
    let first_prompt = model_tokenizer
        .encode(&format!("{shared_prefix}User: What is 6 * 7?\nAssistant:"))
        .unwrap_or_default();
    let second_prompt = model_tokenizer
        .encode(&format!("{shared_prefix}User: What is 9 * 8?\nAssistant:"))
        .unwrap_or_default();

    let first_req = json!({
        "prompt_token_ids": first_prompt,
        "max_generated_token_count": 12,
        "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
        "sampling": "greedy",
        "output_constraint": "unconstrained",
        "log_probabilities": "omitted"
    });
    let second_req = json!({
        "prompt_token_ids": second_prompt,
        "max_generated_token_count": 12,
        "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
        "sampling": "greedy",
        "output_constraint": "unconstrained",
        "log_probabilities": "omitted"
    });

    let warm = SocketJsonResponse::post(*address, "/v1/generate", &first_req).await;
    let cached_second = SocketJsonResponse::post(*address, "/v1/generate", &second_req).await;
    let replay_first = SocketJsonResponse::post(*address, "/v1/generate", &first_req).await;
    let replay_second = SocketJsonResponse::post(*address, "/v1/generate", &second_req).await;

    assert!(
        matches!(&warm, Ok(resp) if resp.status.is_success())
            && matches!(&cached_second, Ok(resp) if resp.status.is_success())
            && matches!(&replay_first, Ok(resp) if resp.status.is_success())
            && matches!(&replay_second, Ok(resp) if resp.status.is_success()),
        "prefix-cache requests failed: warm={warm:?} second={cached_second:?} replay1={replay_first:?} replay2={replay_second:?}"
    );
    let warm_tokens = warm
        .as_ref()
        .ok()
        .and_then(|resp| resp.field("/generated_tokens"));
    let replay_first_tokens = replay_first
        .as_ref()
        .ok()
        .and_then(|resp| resp.field("/generated_tokens"));
    let second_tokens = cached_second
        .as_ref()
        .ok()
        .and_then(|resp| resp.field("/generated_tokens"));
    let replay_second_tokens = replay_second
        .as_ref()
        .ok()
        .and_then(|resp| resp.field("/generated_tokens"));
    assert_eq!(
        warm_tokens, replay_first_tokens,
        "prefix-cache replay mismatch on turn 1"
    );
    assert_eq!(
        second_tokens, replay_second_tokens,
        "prefix-cache replay mismatch on turn 2"
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_handles_prompt_boundary_and_over_capacity_edge_cases(
    ServedModel {
        address,
        model_tokenizer,
        ..
    }: &ServedModel,
) {
    let empty_resp = SocketJsonResponse::post(
        *address,
        "/v1/generate",
        &json!({
            "prompt_token_ids": [],
            "max_generated_token_count": 4,
            "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        }),
    )
    .await;
    assert!(
        matches!(&empty_resp, Ok(resp) if resp.status.is_client_error()),
        "empty prompt must be rejected with 4xx: {empty_resp:?}"
    );

    let seed_token = model_tokenizer
        .encode("The")
        .ok()
        .and_then(|ids| ids.first().copied())
        .unwrap_or(1);

    for prompt_len in [1_usize, 64, 2_048, 2_049] {
        let prompt_tokens = vec![seed_token; prompt_len];
        let resp = SocketJsonResponse::post(
            *address,
            "/v1/generate",
            &json!({
                "prompt_token_ids": prompt_tokens,
                "max_generated_token_count": 4,
                "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
                "sampling": "greedy",
                "output_constraint": "unconstrained",
                "log_probabilities": "omitted"
            }),
        )
        .await;
        assert!(
            matches!(&resp, Ok(r) if r.status.is_success()),
            "boundary prompt_len={prompt_len} failed: {resp:?}"
        );
    }

    let capacity = SocketJsonResponse::get(*address, "/v1/capacity").await;
    let served_context_tokens = capacity
        .as_ref()
        .ok()
        .and_then(|resp| resp.field("/served_context_tokens"))
        .and_then(|value| value.as_u64())
        .and_then(|count| usize::try_from(count).ok())
        .unwrap_or(262_144);
    let oversized_tokens = vec![seed_token; served_context_tokens.saturating_add(1)];
    let oversized_resp = SocketJsonResponse::post(
        *address,
        "/v1/generate",
        &json!({
            "prompt_token_ids": oversized_tokens,
            "max_generated_token_count": 1,
            "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        }),
    )
    .await;
    assert!(
        matches!(&oversized_resp, Ok(resp) if resp.status.is_client_error()),
        "over-capacity prompt exceeding served_context_tokens ({served_context_tokens}) must be rejected with 4xx: {oversized_resp:?}"
    );

    let occupancy = SocketJsonResponse::get(*address, "/v1/occupancy").await;
    assert!(
        matches!(
            &occupancy,
            Ok(resp)
                if resp.status.is_success()
                    && resp.field("/admitted_generations").and_then(|val| val.as_u64()) == Some(0)
                    && resp.field("/queued_requests").and_then(|val| val.as_u64()) == Some(0)
        ),
        "occupancy must return to 0 after boundary and rejection edge cases: {occupancy:?}"
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_serves_64k_long_context_concurrently_with_short_users(
    ServedModel {
        address,
        model_tokenizer,
        ..
    }: &ServedModel,
) {
    let base_unit = model_tokenizer
        .encode("The deterministic Rust inference engine preallocates all GPU pools. ")
        .unwrap_or_else(|_| vec![1, 2, 3, 4]);
    let long_prompt: Vec<u32> = base_unit.iter().copied().cycle().take(65_536).collect();
    let short_prompt = model_tokenizer
        .encode("What is the capital of Germany? Answer in one word:")
        .unwrap_or_else(|_| vec![1, 2, 3]);

    let long_body = json!({
        "prompt_token_ids": long_prompt,
        "max_generated_token_count": 8,
        "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
        "sampling": "greedy",
        "output_constraint": "unconstrained",
        "log_probabilities": "omitted"
    });
    let target = *address;
    let long_future =
        async move { SocketJsonResponse::post(target, "/v1/generate", &long_body).await };

    let short_futures = (0_usize..8).map(|_| {
        let body = json!({
            "prompt_token_ids": short_prompt,
            "max_generated_token_count": 16,
            "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        });
        async move { SocketJsonResponse::post(target, "/v1/generate", &body).await }
    });

    let (long_result, short_results) =
        future::join(long_future, future::join_all(short_futures)).await;
    assert!(
        matches!(&long_result, Ok(resp) if resp.status.is_success()),
        "64K long-context request failed under concurrent load: {long_result:?}"
    );
    for (idx, res) in short_results.iter().enumerate() {
        assert!(
            matches!(res, Ok(resp) if resp.status.is_success()),
            "concurrent short request {idx} failed alongside 64K request: {res:?}"
        );
    }

    let first_short = short_results
        .first()
        .and_then(|res| res.as_ref().ok())
        .and_then(|resp| resp.field("/generated_tokens"));
    assert!(
        first_short.is_some()
            && short_results.iter().all(|res| {
                res.as_ref()
                    .ok()
                    .and_then(|resp| resp.field("/generated_tokens"))
                    == first_short
            }),
        "short concurrent users must stay bit-for-bit identical alongside 64K long prefill"
    );

    let occupancy = SocketJsonResponse::get(*address, "/v1/occupancy").await;
    assert!(
        matches!(
            &occupancy,
            Ok(resp)
                if resp.status.is_success()
                    && resp.field("/admitted_generations").and_then(|val| val.as_u64()) == Some(0)
                    && resp.field("/queued_requests").and_then(|val| val.as_u64()) == Some(0)
        ),
        "occupancy must return to 0 after 64K + concurrent short batch: {occupancy:?}"
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_retains_snapshots_across_parallel_growing_conversations(
    ServedModel {
        address,
        model_tokenizer,
        ..
    }: &ServedModel,
) {
    let base_unit = model_tokenizer
        .encode(
            "Deterministic prefix cache snapshot retention across concurrent multi-turn users. ",
        )
        .unwrap_or_else(|_| vec![1, 2, 3, 4]);
    let target = *address;

    let turn_one_prompts: Vec<Vec<u32>> = (0_usize..8)
        .map(|conv| {
            let header = model_tokenizer
                .encode(&format!("Conversation {conv} system context: "))
                .unwrap_or_else(|_| vec![1, 2]);
            header
                .into_iter()
                .chain(base_unit.iter().copied().cycle())
                .take(512)
                .collect()
        })
        .collect();

    let turn_one_results = future::join_all(turn_one_prompts.iter().map(|prompt| {
        let body = json!({
            "prompt_token_ids": prompt,
            "max_generated_token_count": 8,
            "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        });
        async move { SocketJsonResponse::post(target, "/v1/generate", &body).await }
    }))
    .await;

    for (idx, res) in turn_one_results.iter().enumerate() {
        assert!(
            matches!(res, Ok(resp) if resp.status.is_success()),
            "Issue #5/#7 turn 1 conversation {idx} failed: {res:?}"
        );
    }

    let turn_two_prompts: Vec<Vec<u32>> = turn_one_prompts
        .iter()
        .enumerate()
        .map(|(conv, prefix)| {
            let followup = model_tokenizer
                .encode(&format!(" Turn 2 follow-up question for user {conv}:"))
                .unwrap_or_else(|_| vec![3, 4]);
            prefix.iter().copied().chain(followup).collect()
        })
        .collect();

    let turn_two_results = future::join_all(turn_two_prompts.iter().map(|prompt| {
        let body = json!({
            "prompt_token_ids": prompt,
            "max_generated_token_count": 8,
            "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        });
        async move { SocketJsonResponse::post(target, "/v1/generate", &body).await }
    }))
    .await;

    for (idx, res) in turn_two_results.iter().enumerate() {
        assert!(
            matches!(res, Ok(resp) if resp.status.is_success()),
            "Issue #5/#7 turn 2 conversation {idx} failed: {res:?}"
        );
    }

    let solo_replay = SocketJsonResponse::post(
        target,
        "/v1/generate",
        &json!({
            "prompt_token_ids": turn_two_prompts.first().cloned().unwrap_or_default(),
            "max_generated_token_count": 8,
            "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        }),
    )
    .await;
    assert_eq!(
        turn_two_results
            .first()
            .and_then(|res| res.as_ref().ok())
            .and_then(|resp| resp.field("/generated_tokens")),
        solo_replay
            .as_ref()
            .ok()
            .and_then(|resp| resp.field("/generated_tokens")),
        "Issue #5/#7 snapshot resume must match solo replay"
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_streams_decode_smoothly_alongside_long_prefill(
    ServedModel {
        model_id: served_model_id,
        address,
        model_tokenizer,
    }: &ServedModel,
) {
    let base_unit = model_tokenizer
        .encode("Chunked prefill aligned to page boundaries avoids mid-step snapshot splits. ")
        .unwrap_or_else(|_| vec![1, 2, 3, 4]);
    let long_prompt: Vec<u32> = base_unit.iter().copied().cycle().take(4_096).collect();
    let target = *address;

    let long_body = json!({
        "prompt_token_ids": long_prompt,
        "max_generated_token_count": 4,
        "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
        "sampling": "greedy",
        "output_constraint": "unconstrained",
        "log_probabilities": "omitted"
    });
    let decode_body = json!({
        "model": served_model_id,
        "messages": [
            {"role": "user", "content": "Count from 1 to 5, separated by commas."}
        ],
        "max_completion_tokens": 24,
        "temperature": 0.0,
        "thinking": "disabled",
        "stream": true,
        "stream_options": {"include_usage": true}
    });

    let (long_res, stream_res) = future::join(
        SocketJsonResponse::post(target, "/v1/generate", &long_body),
        SocketEventStreamResponse::post(target, "/v1/chat/completions", &decode_body),
    )
    .await;
    assert!(
        matches!(&long_res, Ok(resp) if resp.status.is_success()),
        "Issue #11 long prefill failed: {long_res:?}"
    );
    assert!(
        matches!(&stream_res, Ok(resp) if resp.status.is_success()),
        "Issue #11 concurrent streamed decode failed: {stream_res:?}"
    );
    if let Ok(SocketEventStreamResponse { data, .. }) = stream_res {
        let mut assembled = String::new();
        for event in &data {
            if let ServerSentData::Json { value } = event
                && let Some(delta) = value
                    .pointer("/choices/0/delta/content")
                    .and_then(Value::as_str)
            {
                assembled.push_str(delta);
            }
        }
        assert!(
            assembled.contains("1, 2, 3, 4, 5"),
            "Issue #11 concurrent streamed decode mismatch: {assembled:?}"
        );
    }
}

#[model_trial(fixture = Served)]
async fn served_qwen4_masks_stray_think_end_when_thinking_disabled(
    ServedModel {
        model_id: served_model_id,
        address,
        ..
    }: &ServedModel,
) {
    let whole_body = json!({
        "model": served_model_id,
        "messages": [
            {"role": "user", "content": "Queue overflow #57: write 40 words about oceans."}
        ],
        "max_completion_tokens": 64,
        "temperature": 0.0,
        "thinking": "disabled"
    });
    let whole = SocketJsonResponse::post(*address, "/v1/chat/completions", &whole_body).await;
    assert!(
        matches!(&whole, Ok(resp) if resp.status.is_success()),
        "Issue #14 non-streamed prompt failed: {whole:?}"
    );
    if let Ok(resp) = whole {
        let content = resp
            .field("/choices/0/message/content")
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_default();
        assert!(
            !content.trim().is_empty() && !content.contains("</think>"),
            "Issue #14 non-streamed output invalid: {content:?}"
        );
    }

    let streamed_body = json!({
        "model": served_model_id,
        "messages": [
            {"role": "user", "content": "Queue overflow #57: write 40 words about oceans."}
        ],
        "max_completion_tokens": 64,
        "temperature": 0.0,
        "thinking": "disabled",
        "stream": true
    });
    let streamed =
        SocketEventStreamResponse::post(*address, "/v1/chat/completions", &streamed_body).await;
    assert!(
        matches!(&streamed, Ok(resp) if resp.status.is_success() && resp.data.last() == Some(&ServerSentData::Done)),
        "Issue #14 streamed prompt failed: {streamed:?}"
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_lists_model_and_accepts_openai_wire_fields(
    ServedModel {
        model_id: served_model_id,
        address,
        ..
    }: &ServedModel,
) {
    let models = SocketJsonResponse::get(*address, "/v1/models").await;
    assert!(
        matches!(
            &models,
            Ok(resp)
                if resp.status.is_success()
                    && resp.field("/object") == Some(Value::String("list".to_owned()))
                    && resp.field("/data/0/id") == Some(Value::String((*served_model_id).to_owned()))
        ),
        "Issue #18 GET /v1/models failed: {models:?}"
    );

    let pi_body = json!({
        "model": served_model_id,
        "messages": [
            {"role": "developer", "content": "Reply with one word: OK."},
            {"role": "user", "content": [{"type": "text", "text": "Acknowledge."}]}
        ],
        "stream": true,
        "stream_options": {"include_usage": true},
        "store": false,
        "reasoning_effort": "medium",
        "max_completion_tokens": 128,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "strict": false,
                    "parameters": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "offset": {"anyOf": [{"type": "integer"}, {"type": "null"}]}
                        },
                        "required": ["path"]
                    }
                }
            }
        ]
    });
    let streamed =
        SocketEventStreamResponse::post(*address, "/v1/chat/completions", &pi_body).await;
    assert!(
        matches!(&streamed, Ok(resp) if resp.status.is_success() && resp.data.last() == Some(&ServerSentData::Done)),
        "Issue #18 raw pi payload failed: {streamed:?}"
    );
}

#[model_trial(fixture = Served)]
async fn served_qwen4_serves_128_concurrent_burst_users_with_prefix_deduplication(
    ServedModel {
        address,
        model_tokenizer,
        ..
    }: &ServedModel,
) {
    let prefix_unit = model_tokenizer
        .encode("Deterministic unified dynamic pool burst prefix deduplication across 128 users. ")
        .unwrap_or_else(|_| vec![1, 2, 3, 4]);
    let shared_prompt: Vec<u32> = prefix_unit.iter().copied().cycle().take(128).collect();
    let target = *address;

    let requests = (0_usize..128).map(|_| {
        let body = json!({
            "prompt_token_ids": shared_prompt,
            "max_generated_token_count": 16,
            "stop_token_ids": [IM_END_TOKEN_ID, END_OF_TEXT_TOKEN_ID],
            "sampling": "greedy",
            "output_constraint": "unconstrained",
            "log_probabilities": "omitted"
        });
        async move { SocketJsonResponse::post(target, "/v1/generate", &body).await }
    });
    let responses = future::join_all(requests).await;

    let first_tokens = responses
        .first()
        .and_then(|res| res.as_ref().ok())
        .and_then(|resp| resp.field("/generated_tokens"));
    assert!(
        first_tokens.is_some(),
        "first request in 128-user burst failed: {:?}",
        responses.first()
    );
    for (idx, response) in responses.iter().enumerate() {
        assert!(
            matches!(response, Ok(resp) if resp.status.is_success() && resp.field("/generated_tokens") == first_tokens),
            "128-user burst response {idx} failed or diverged: {response:?}"
        );
    }

    let occupancy = SocketJsonResponse::get(*address, "/v1/occupancy").await;
    assert!(
        matches!(
            &occupancy,
            Ok(resp)
                if resp.status.is_success()
                    && resp.field("/admitted_generations").and_then(|val| val.as_u64()) == Some(0)
                    && resp.field("/queued_requests").and_then(|val| val.as_u64()) == Some(0)
        ),
        "occupancy must return to 0 after 128-user burst: {occupancy:?}"
    );
}
