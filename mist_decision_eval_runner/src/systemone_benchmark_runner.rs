use std::net::SocketAddr;

use futures_util::future;
use serde_json::Value;
use serde_json::json;

use mist_decision_codec::decision_invariance_mode::DecisionInvarianceMode;
use mist_decision_eval_metrics::decision_eval_observation::DecisionEvalObservation;
use mist_decision_eval_metrics::decision_eval_summary::DecisionEvalSummary;
use mist_decision_eval_metrics::invariance_metrics::InvarianceMetrics;
use mist_http_test_client::socket_json_response::SocketJsonResponse;

use crate::decision_benchmark_item::DecisionBenchmarkItem;
use crate::decision_eval_runner_error::DecisionEvalRunnerError;
use crate::systemone_evaluation_report::SystemOneEvaluationReport;

const EVAL_BATCH_CONCURRENCY: usize = 8;

/// Evaluates normalized decision benchmark items against a live `POST /v1/systemone` endpoint.
#[derive(Clone, Copy, Debug)]
pub struct SystemOneBenchmarkRunner<'model> {
    pub address: SocketAddr,
    pub served_model_id: &'model str,
}

impl SystemOneBenchmarkRunner<'_> {
    /// Evaluates `items` under `mode`.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionEvalRunnerError`] when HTTP evaluation or metric aggregation fails.
    pub async fn evaluate_items(
        &self,
        items: &[DecisionBenchmarkItem],
        mode: DecisionInvarianceMode,
    ) -> Result<SystemOneEvaluationReport, DecisionEvalRunnerError> {
        let mut observations = Vec::with_capacity(items.len());
        for chunk in items.chunks(EVAL_BATCH_CONCURRENCY) {
            let chunk_observations = future::try_join_all(
                chunk
                    .iter()
                    .map(|item| self.evaluate_single_item(item, mode, None)),
            )
            .await?;
            observations.extend(chunk_observations);
        }
        let summary = DecisionEvalSummary::from_observations(&observations)
            .map_err(DecisionEvalRunnerError::MetricsFailed)?;
        Ok(SystemOneEvaluationReport {
            summary,
            observations,
        })
    }

    /// Evaluates structural permutation invariance by applying a non-cyclic transposition
    /// to each item's option list and remapping returned probabilities back to canonical order.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionEvalRunnerError`] when HTTP evaluation or invariance aggregation fails.
    pub async fn evaluate_permutation_invariance(
        &self,
        items: &[DecisionBenchmarkItem],
        baseline_observations: &[DecisionEvalObservation],
        mode: DecisionInvarianceMode,
    ) -> Result<InvarianceMetrics, DecisionEvalRunnerError> {
        let mut perturbed_observations = Vec::with_capacity(items.len());
        for chunk in items.chunks(EVAL_BATCH_CONCURRENCY) {
            let chunk_observations = future::try_join_all(chunk.iter().map(|item| async move {
                let mut order: Vec<usize> = (0..item.options.len()).collect();
                if order.len() >= 2 {
                    order.swap(0, 1);
                }
                if order.len() >= 4 {
                    let last_index = order.len().saturating_sub(1);
                    order.swap(2, last_index);
                }
                self.evaluate_single_item(item, mode, Some(&order)).await
            }))
            .await?;
            perturbed_observations.extend(chunk_observations);
        }
        InvarianceMetrics::compute(baseline_observations, &perturbed_observations)
            .map_err(DecisionEvalRunnerError::MetricsFailed)
    }

    async fn evaluate_single_item(
        &self,
        DecisionBenchmarkItem {
            id,
            group_id,
            state,
            criterion,
            options,
            true_index,
            abstention_option_index,
            option_scores,
            soft_target_probabilities,
        }: &DecisionBenchmarkItem,
        mode: DecisionInvarianceMode,
        permutation: Option<&[usize]>,
    ) -> Result<DecisionEvalObservation, DecisionEvalRunnerError> {
        let presented_options: Vec<String> = permutation.map_or_else(
            || options.clone(),
            |order| {
                order
                    .iter()
                    .filter_map(|&index| options.get(index).cloned())
                    .collect()
            },
        );
        let response = SocketJsonResponse::post(
            self.address,
            "/v1/systemone",
            &json!({
                "model": self.served_model_id,
                "mode": mode,
                "state": state,
                "questions": [{
                    "criterion": criterion,
                    "options": presented_options,
                }],
            }),
        )
        .await
        .map_err(|source| DecisionEvalRunnerError::HttpRequestFailed {
            item_id: id.clone(),
            source,
        })?;
        if !response.status.is_success() {
            return Err(DecisionEvalRunnerError::NonSuccessStatus {
                item_id: id.clone(),
                status: response.status.as_u16(),
                body: response.body.to_string(),
            });
        }
        let raw_probabilities: Vec<f64> = response
            .field("/decisions/0/probabilities")
            .and_then(|value| value.as_array().cloned())
            .and_then(|arr| arr.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>())
            .filter(|probs| probs.len() == options.len())
            .ok_or_else(|| DecisionEvalRunnerError::MissingDecisionPayload {
                item_id: id.clone(),
            })?;
        let raw_selected_index = response
            .field("/decisions/0/selected_option_index")
            .and_then(|value| value.as_u64())
            .and_then(|value| usize::try_from(value).ok())
            .filter(|&index| index < options.len())
            .ok_or_else(|| DecisionEvalRunnerError::MissingDecisionPayload {
                item_id: id.clone(),
            })?;

        let (probabilities, predicted_index) = permutation.map_or_else(
            || (raw_probabilities.clone(), raw_selected_index),
            |order| {
                let mut canonical = vec![0.0_f64; options.len()];
                for (&original_index, &prob) in order.iter().zip(&raw_probabilities) {
                    for (idx, slot) in canonical.iter_mut().enumerate() {
                        if idx == original_index {
                            *slot = prob;
                        }
                    }
                }
                let canonical_selected_index = order.get(raw_selected_index).copied().unwrap_or(0);
                (canonical, canonical_selected_index)
            },
        );
        let confidence = probabilities.get(predicted_index).copied().unwrap_or(0.0);

        Ok(DecisionEvalObservation {
            group_id: group_id.clone(),
            probabilities,
            predicted_index,
            true_index: *true_index,
            confidence,
            is_abstention_case: *abstention_option_index == Some(*true_index),
            abstention_option_index: *abstention_option_index,
            option_scores: option_scores.clone(),
            soft_target_probabilities: soft_target_probabilities.clone(),
        })
    }
}
