use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;

pub struct LogitRowStatistics {
    pub top_one_token_id: u32,
    pub log_normalizer: f64,
}

impl LogitRowStatistics {
    pub fn of_logits(logits: &[f64]) -> Result<Self, Qwen4FidelityMetricsError> {
        let mut top_one_token_id = 0_u32;
        let mut max_logit = f64::NEG_INFINITY;

        for (index, &value) in logits.iter().enumerate() {
            if !value.is_finite() {
                return Err(Qwen4FidelityMetricsError::NonFiniteLogit { index });
            }
            if value > max_logit {
                max_logit = value;
                top_one_token_id = u32::try_from(index).unwrap_or(0);
            }
        }

        let sum_exp: f64 = logits.iter().map(|&logit| (logit - max_logit).exp()).sum();

        Ok(Self {
            top_one_token_id,
            log_normalizer: max_logit + sum_exp.ln(),
        })
    }
}
