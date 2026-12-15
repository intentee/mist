use serde::Deserialize;
use serde::Serialize;

use crate::decision_codec_error::DecisionCodecError;

const MAX_INVARIANT_CYCLIC_ORDERS: usize = 6;
const FAST_CALIBRATED_TEMPERATURE: f64 = 2.9045;
const BALANCED_CALIBRATED_TEMPERATURE: f64 = 2.8687;
const INVARIANT_CALIBRATED_TEMPERATURE: f64 = 2.7130;

/// Option-order debiasing mode for System-1 logit readout.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionInvarianceMode {
    Fast,
    #[default]
    Balanced,
    Invariant,
}

impl DecisionInvarianceMode {
    #[must_use]
    pub const fn default_temperature(self) -> f64 {
        match self {
            Self::Fast => FAST_CALIBRATED_TEMPERATURE,
            Self::Balanced => BALANCED_CALIBRATED_TEMPERATURE,
            Self::Invariant => INVARIANT_CALIBRATED_TEMPERATURE,
        }
    }

    /// Generates the deterministic option display permutations for `option_count` options.
    #[must_use]
    pub fn permutation_orders(self, option_count: usize) -> Vec<Vec<usize>> {
        if option_count == 0 {
            return Vec::new();
        }
        match self {
            Self::Fast => vec![(0..option_count).collect()],
            Self::Balanced => vec![
                (0..option_count).collect(),
                (0..option_count).rev().collect(),
            ],
            Self::Invariant => {
                let shift_count = option_count.min(MAX_INVARIANT_CYCLIC_ORDERS);
                (0..shift_count)
                    .map(|shift_index| {
                        let offset = shift_index
                            .saturating_mul(option_count)
                            .checked_div(shift_count)
                            .unwrap_or(0);
                        (0..option_count)
                            .map(|position| {
                                position
                                    .saturating_add(offset)
                                    .checked_rem(option_count)
                                    .unwrap_or(0)
                            })
                            .collect()
                    })
                    .collect()
            }
        }
    }

    /// Resolves an optional caller temperature override or returns the mode's calibrated default.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionCodecError::InvalidTemperature`] when the resolved temperature is non-finite or non-positive.
    pub fn resolve_temperature(self, requested: Option<f64>) -> Result<f64, DecisionCodecError> {
        let resolved = requested.unwrap_or_else(|| self.default_temperature());
        if resolved.is_finite() && resolved > 0.0 {
            Ok(resolved)
        } else {
            Err(DecisionCodecError::InvalidTemperature)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DecisionInvarianceMode;

    #[test]
    fn modes_produce_expected_orders_and_calibrated_temperatures() {
        assert_eq!(
            DecisionInvarianceMode::default(),
            DecisionInvarianceMode::Balanced
        );
        assert!(DecisionInvarianceMode::Fast.default_temperature() > 2.0);
        assert!(DecisionInvarianceMode::Balanced.default_temperature() > 2.0);
        assert!(DecisionInvarianceMode::Invariant.default_temperature() > 2.0);
        assert_eq!(DecisionInvarianceMode::Fast.permutation_orders(0).len(), 0);
        assert_eq!(
            DecisionInvarianceMode::Fast.permutation_orders(3),
            vec![vec![0, 1, 2]]
        );
        assert_eq!(
            DecisionInvarianceMode::Balanced.permutation_orders(3),
            vec![vec![0, 1, 2], vec![2, 1, 0]]
        );
        assert_eq!(
            DecisionInvarianceMode::Invariant.permutation_orders(3),
            vec![vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]]
        );
        assert_eq!(
            DecisionInvarianceMode::Invariant
                .permutation_orders(12)
                .len(),
            6
        );
        assert!(
            DecisionInvarianceMode::Balanced
                .resolve_temperature(None)
                .is_ok()
        );
        assert!(
            DecisionInvarianceMode::Fast
                .resolve_temperature(Some(1.5))
                .is_ok()
        );
        assert!(
            DecisionInvarianceMode::Fast
                .resolve_temperature(Some(0.0))
                .is_err()
        );
    }
}
