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
async fn served_qwen4_reports_dual_pool_capacity_and_health(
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
        assert!(
            host_pinned_budget >= 20_000_000_000,
            "expected >= 20 GB host pinned budget, got {host_pinned_budget}: {}",
            resp.body
        );
        assert!(
            recurrent_slots >= 32,
            "expected >= 32 recurrent slots on RTX 5090, got {recurrent_slots}: {}",
            resp.body
        );
        assert!(
            kv_pages >= 1_024,
            "expected >= 1024 KV pages on RTX 5090, got {kv_pages}: {}",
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
