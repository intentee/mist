use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use mist_philox::philox4x32_10::Philox4x32_10;

use crate::philox_seed::PhiloxSeed;
use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;

struct ClusterDeltaAggregate {
    delta_sum: f64,
    item_count: usize,
}

/// Deterministic Philox4x32-10 cluster-level paired-bootstrap 95% confidence interval for `(served - reference)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusteredPairedBootstrapConfidenceInterval {
    pub reference_mean: f64,
    pub served_mean: f64,
    pub mean_difference: f64,
    pub lower_bound_95: f64,
    pub upper_bound_95: f64,
    pub cluster_count: usize,
}

impl ClusteredPairedBootstrapConfidenceInterval {
    /// Computes a deterministic paired-bootstrap 95% CI resampling whole clusters (Miller 2024).
    ///
    /// Reduces to standard item-level paired bootstrap when every item has a distinct `cluster_id`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4FidelityMetricsError`] if inputs are empty, mismatched in length, contain non-finite values, or exceed `u32`.
    pub fn compute(
        reference_values: &[f64],
        served_values: &[f64],
        cluster_ids: &[u64],
        resample_count: NonZeroUsize,
        seed: u64,
    ) -> Result<Self, Qwen4FidelityMetricsError> {
        if reference_values.is_empty() {
            return Err(Qwen4FidelityMetricsError::EmptyObservations);
        }
        if reference_values.len() != served_values.len() {
            return Err(Qwen4FidelityMetricsError::LengthMismatch {
                reference_len: reference_values.len(),
                served_len: served_values.len(),
            });
        }
        if reference_values.len() != cluster_ids.len() {
            return Err(Qwen4FidelityMetricsError::ClusterIdsLengthMismatch {
                observation_len: reference_values.len(),
                cluster_ids_len: cluster_ids.len(),
            });
        }

        let mut clusters: BTreeMap<u64, ClusterDeltaAggregate> = BTreeMap::new();
        let mut ref_sum = 0.0_f64;
        let mut served_sum = 0.0_f64;

        for (index, ((&ref_val, &served_val), &cluster_id)) in reference_values
            .iter()
            .zip(served_values)
            .zip(cluster_ids)
            .enumerate()
        {
            if !ref_val.is_finite() || !served_val.is_finite() {
                return Err(Qwen4FidelityMetricsError::NonFiniteValue { index });
            }
            ref_sum += ref_val;
            served_sum += served_val;
            let entry = clusters.entry(cluster_id).or_insert(ClusterDeltaAggregate {
                delta_sum: 0.0_f64,
                item_count: 0_usize,
            });
            entry.delta_sum += served_val - ref_val;
            entry.item_count = entry.item_count.saturating_add(1);
        }

        let cluster_list: Vec<ClusterDeltaAggregate> = clusters.into_values().collect();
        let cluster_count_u32 = u32::try_from(cluster_list.len()).map_err(|_| {
            Qwen4FidelityMetricsError::ObservationCountExceedsU32 {
                count: cluster_list.len(),
            }
        })?;
        let item_count_u32 = u32::try_from(reference_values.len()).map_err(|_| {
            Qwen4FidelityMetricsError::ObservationCountExceedsU32 {
                count: reference_values.len(),
            }
        })?;
        let item_denom = f64::from(item_count_u32);
        let reference_mean = ref_sum / item_denom;
        let served_mean = served_sum / item_denom;
        let mean_difference = served_mean - reference_mean;

        let philox = Philox4x32_10::new(PhiloxSeed(seed).key_words());
        let mut bootstrap_means = Vec::with_capacity(resample_count.get());

        for resample_idx in 0..resample_count.get() {
            bootstrap_means.push(Self::resample_cluster_mean(
                &philox,
                resample_idx,
                &cluster_list,
                cluster_count_u32,
                item_denom,
            ));
        }

        bootstrap_means.sort_by(f64::total_cmp);

        let lower_index = bootstrap_means
            .len()
            .saturating_mul(25)
            .div_ceil(1000)
            .saturating_sub(1);
        let upper_index = bootstrap_means
            .len()
            .saturating_mul(975)
            .div_ceil(1000)
            .saturating_sub(1);

        Ok(Self {
            reference_mean,
            served_mean,
            mean_difference,
            lower_bound_95: bootstrap_means
                .get(lower_index)
                .or_else(|| bootstrap_means.first())
                .copied()
                .unwrap_or(0.0),
            upper_bound_95: bootstrap_means
                .get(upper_index)
                .or_else(|| bootstrap_means.last())
                .copied()
                .unwrap_or(0.0),
            cluster_count: cluster_list.len(),
        })
    }

    fn resample_cluster_mean(
        philox: &Philox4x32_10,
        resample_idx: usize,
        cluster_list: &[ClusterDeltaAggregate],
        cluster_count_u32: u32,
        item_denom: f64,
    ) -> f64 {
        let resample_u32 = u32::try_from(resample_idx).unwrap_or(u32::MAX);
        let mut delta_sum = 0.0_f64;
        let mut weight_sum = 0_usize;
        let mut remaining = cluster_list.len();

        for block_idx in 0..cluster_list.len().div_ceil(4) {
            let block_u32 = u32::try_from(block_idx).unwrap_or(u32::MAX);
            let random_words = philox.block([resample_u32, block_u32, 0, 0]);
            let take_count = remaining.min(4);
            remaining = remaining.saturating_sub(take_count);
            for &random_word in random_words.iter().take(take_count) {
                let sampled_index =
                    usize::try_from(random_word.checked_rem(cluster_count_u32).unwrap_or(0))
                        .unwrap_or(0);
                if let Some(&ClusterDeltaAggregate {
                    delta_sum: cluster_delta_sum,
                    item_count: cluster_weight,
                }) = cluster_list.get(sampled_index)
                {
                    delta_sum += cluster_delta_sum;
                    weight_sum = weight_sum.saturating_add(cluster_weight);
                }
            }
        }

        let weight_denom = u32::try_from(weight_sum).map_or(item_denom, f64::from);
        delta_sum / weight_denom
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::ClusteredPairedBootstrapConfidenceInterval;
    use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;

    #[test]
    fn clustered_ci_widens_relative_to_iid_under_correlated_clusters() {
        let reference = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let served = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let iid_clusters = [0, 1, 2, 3, 4, 5, 6, 7];
        let grouped_clusters = [0, 0, 0, 0, 1, 1, 1, 1];
        let resamples = NonZeroUsize::new(1000).expect("non-zero");

        let iid = ClusteredPairedBootstrapConfidenceInterval::compute(
            &reference,
            &served,
            &iid_clusters,
            resamples,
            42,
        )
        .expect("iid");
        let grouped = ClusteredPairedBootstrapConfidenceInterval::compute(
            &reference,
            &served,
            &grouped_clusters,
            resamples,
            42,
        )
        .expect("grouped");

        assert_eq!(iid.cluster_count, 8);
        assert_eq!(grouped.cluster_count, 2);
        assert!((iid.mean_difference - 0.5).abs() < 1e-12);
        assert!((grouped.mean_difference - 0.5).abs() < 1e-12);
        assert!(
            (grouped.upper_bound_95 - grouped.lower_bound_95)
                > (iid.upper_bound_95 - iid.lower_bound_95)
        );
    }

    #[test]
    fn rejects_invalid_inputs() {
        let resamples = NonZeroUsize::new(10).expect("non-zero");
        assert_eq!(
            ClusteredPairedBootstrapConfidenceInterval::compute(&[], &[], &[], resamples, 1),
            Err(Qwen4FidelityMetricsError::EmptyObservations)
        );
        assert_eq!(
            ClusteredPairedBootstrapConfidenceInterval::compute(
                &[1.0],
                &[1.0, 2.0],
                &[0],
                resamples,
                1
            ),
            Err(Qwen4FidelityMetricsError::LengthMismatch {
                reference_len: 1,
                served_len: 2,
            })
        );
        assert_eq!(
            ClusteredPairedBootstrapConfidenceInterval::compute(
                &[1.0],
                &[1.0],
                &[0, 1],
                resamples,
                1
            ),
            Err(Qwen4FidelityMetricsError::ClusterIdsLengthMismatch {
                observation_len: 1,
                cluster_ids_len: 2,
            })
        );
        assert_eq!(
            ClusteredPairedBootstrapConfidenceInterval::compute(
                &[f64::NAN],
                &[1.0],
                &[0],
                resamples,
                1
            ),
            Err(Qwen4FidelityMetricsError::NonFiniteValue { index: 0 })
        );
    }
}
