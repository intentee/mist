use std::fs;
use std::path::Path;
use std::path::PathBuf;

use serde::Deserialize;
use serde::Serialize;

use mist_qwen4_fidelity_metrics::top_k_log_probability_entry::TopKLogProbabilityEntry;

use crate::bf16_prompt_baseline::Bf16PromptBaseline;
use crate::bf16_reference_fixture_error::Bf16ReferenceFixtureError;

/// Version-pinned official BF16 reference log-probability fixture for Qwen4-35B-A3B.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Bf16ReferenceFixture {
    pub checkpoint_commit_sha: String,
    pub prompts: Vec<Bf16PromptBaseline>,
}

impl Bf16ReferenceFixture {
    /// Reads and deserializes a [`Bf16ReferenceFixture`] from `path`.
    ///
    /// # Errors
    ///
    /// Returns [`Bf16ReferenceFixtureError`] when reading or parsing fails.
    pub fn read_from_path(path: &Path) -> Result<Self, Bf16ReferenceFixtureError> {
        fs::read_to_string(path)
            .map_err(Bf16ReferenceFixtureError::FixtureIo)
            .and_then(|text| {
                serde_json::from_str(&text).map_err(Bf16ReferenceFixtureError::FixtureJson)
            })
    }

    /// Returns the workspace path of the checked-in Qwen4-35B-A3B BF16 reference fixture.
    #[must_use]
    pub fn default_fixture_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("qwen4_35b_a3b_bf16_reference.json")
    }

    /// Extracts the top-`top_k` `(token_id, log_probability)` entries from one full vocabulary logit row in `f64`.
    ///
    /// # Errors
    ///
    /// Returns [`Bf16ReferenceFixtureError::InvalidInput`] if `logits` is empty, contains non-finite values, or `top_k` is zero.
    pub fn extract_top_k_log_probabilities(
        logits: &[f32],
        top_k: usize,
    ) -> Result<Vec<TopKLogProbabilityEntry>, Bf16ReferenceFixtureError> {
        let log_probs = Self::log_softmax_f64(logits)?;
        Self::top_k_from_log_probabilities(&log_probs, top_k)
    }

    /// Computes exact `f64` log-softmax values for a full vocabulary logit vector.
    ///
    /// # Errors
    ///
    /// Returns [`Bf16ReferenceFixtureError::InvalidInput`] if `logits` is empty or contains non-finite values.
    pub fn log_softmax_f64(logits: &[f32]) -> Result<Vec<f64>, Bf16ReferenceFixtureError> {
        if logits.is_empty() || logits.iter().any(|val| !val.is_finite()) {
            return Err(Bf16ReferenceFixtureError::InvalidInput {
                reason: "logits must be non-empty and finite",
            });
        }

        let max_logit = logits
            .iter()
            .map(|&val| f64::from(val))
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = logits
            .iter()
            .map(|&val| (f64::from(val) - max_logit).exp())
            .sum();
        let log_norm = max_logit + sum_exp.ln();

        Ok(logits
            .iter()
            .map(|&val| f64::from(val) - log_norm)
            .collect())
    }

    /// Extracts the top-`top_k` `(token_id, log_probability)` entries from precomputed `f64` log-probabilities.
    ///
    /// # Errors
    ///
    /// Returns [`Bf16ReferenceFixtureError::InvalidInput`] if `log_probs` is empty or `top_k` is zero.
    pub fn top_k_from_log_probabilities(
        log_probs: &[f64],
        top_k: usize,
    ) -> Result<Vec<TopKLogProbabilityEntry>, Bf16ReferenceFixtureError> {
        if log_probs.is_empty() || top_k == 0 {
            return Err(Bf16ReferenceFixtureError::InvalidInput {
                reason: "log_probs and top_k must be non-empty",
            });
        }

        let mut ranked: Vec<TopKLogProbabilityEntry> = log_probs
            .iter()
            .copied()
            .enumerate()
            .map(|(idx, log_probability)| TopKLogProbabilityEntry {
                token_id: u32::try_from(idx).unwrap_or(u32::MAX),
                log_probability,
            })
            .collect();
        ranked.sort_by(
            |&TopKLogProbabilityEntry {
                 token_id: left_id,
                 log_probability: left_lp,
             },
             &TopKLogProbabilityEntry {
                 token_id: right_id,
                 log_probability: right_lp,
             }| {
                right_lp
                    .total_cmp(&left_lp)
                    .then_with(|| left_id.cmp(&right_id))
            },
        );
        ranked.truncate(top_k);
        Ok(ranked)
    }

    /// Serializes and writes `self` as formatted JSON to `path`.
    ///
    /// # Errors
    ///
    /// Returns [`Bf16ReferenceFixtureError`] when serialization or file creation fails.
    pub fn write_to_path(&self, path: &Path) -> Result<(), Bf16ReferenceFixtureError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(Bf16ReferenceFixtureError::FixtureIo)?;
        }
        serde_json::to_string_pretty(self)
            .map_err(Bf16ReferenceFixtureError::FixtureJson)
            .and_then(|json| fs::write(path, json).map_err(Bf16ReferenceFixtureError::FixtureIo))
    }
}
