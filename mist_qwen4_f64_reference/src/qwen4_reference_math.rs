use mist_f64_transformer::silu::silu;
use mist_f64_transformer::softplus::softplus;
use mist_f64_vector_math::sigmoid::sigmoid;
use mist_rotary_inverse_frequencies::rotary_inverse_frequencies::RotaryInverseFrequencies;

/// Pure `f64` scalar and vector primitives matching Qwen4's exact mathematical specification.
pub struct Qwen4ReferenceMath;

impl Qwen4ReferenceMath {
    #[must_use]
    pub fn apply_partial_rope(
        head: &[f64],
        rotary_dim: usize,
        position: u32,
        rope_theta: f64,
    ) -> Vec<f64> {
        let mut out = head.to_vec();
        let half = rotary_dim / 2;
        if half == 0 || rotary_dim > head.len() {
            return out;
        }
        let inv_freqs =
            RotaryInverseFrequencies::new(rope_theta, u32::try_from(rotary_dim).unwrap_or(0));

        for (pair_index, &inv_freq) in inv_freqs.values.iter().take(half).enumerate() {
            let angle = f64::from(position) * inv_freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let first = head.get(pair_index).copied().unwrap_or(0.0);
            let second = head
                .get(pair_index.saturating_add(half))
                .copied()
                .unwrap_or(0.0);

            if let Some(slot) = out.get_mut(pair_index) {
                *slot = second.mul_add(-sin_a, first * cos_a);
            }
            if let Some(slot) = out.get_mut(pair_index.saturating_add(half)) {
                *slot = first.mul_add(sin_a, second * cos_a);
            }
        }

        out
    }

    #[must_use]
    pub fn dot(left: &[f64], right: &[f64]) -> f64 {
        left.iter()
            .zip(right)
            .map(|(&left_value, &right_value)| left_value * right_value)
            .sum()
    }

    #[must_use]
    pub fn grouped_zero_centered_rms_norm(
        input: &[f64],
        weight: &[f64],
        group_count: usize,
        group_size: usize,
        epsilon: f64,
    ) -> Vec<f64> {
        let mut output = Vec::with_capacity(input.len());

        for group in 0..group_count {
            let start = group.saturating_mul(group_size);
            let end = start.saturating_add(group_size);
            let slice = input.get(start..end).unwrap_or(&[]);
            let weight_slice = weight.get(start..end).unwrap_or(&[]);
            output.extend(Self::zero_centered_rms_norm(slice, weight_slice, epsilon));
        }

        output
    }

    #[must_use]
    pub fn l2_normalize(input: &[f64], epsilon: f64) -> Vec<f64> {
        let sum_sq: f64 = input.iter().map(|&value| value * value).sum();
        let inv_norm = 1.0 / (sum_sq + epsilon).sqrt();

        input.iter().map(|&value| value * inv_norm).collect()
    }

    #[must_use]
    pub fn rms_norm_with_sigmoid_gate(
        input: &[f64],
        gate: &[f64],
        weight: &[f64],
        epsilon: f64,
    ) -> Vec<f64> {
        let inv_rms = Self::inverse_rms(input, epsilon);

        input
            .iter()
            .zip(gate)
            .zip(weight)
            .map(|((&element, &gate_val), &scale)| (element * inv_rms) * scale * sigmoid(gate_val))
            .collect()
    }

    #[must_use]
    pub fn sigmoid(value: f64) -> f64 {
        sigmoid(value)
    }

    #[must_use]
    pub fn silu(value: f64) -> f64 {
        silu(value)
    }

    #[must_use]
    pub fn softmax(logits: &[f64]) -> Vec<f64> {
        let max_val = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits
            .iter()
            .map(|&logit| (logit - max_val).exp())
            .collect();
        let sum: f64 = exps.iter().copied().sum();

        exps.into_iter().map(|exp_val| exp_val / sum).collect()
    }

    #[must_use]
    pub fn softplus(value: f64) -> f64 {
        softplus(value)
    }

    #[must_use]
    pub fn zero_centered_rms_norm(input: &[f64], weight: &[f64], epsilon: f64) -> Vec<f64> {
        let inv_rms = Self::inverse_rms(input, epsilon);

        input
            .iter()
            .zip(weight)
            .map(|(&element, &scale)| (element * inv_rms) * (1.0 + scale))
            .collect()
    }

    fn inverse_rms(values: &[f64], epsilon: f64) -> f64 {
        let count = f64::from(u32::try_from(values.len()).unwrap_or(1));
        let mean_sq = values.iter().map(|&value| value * value).sum::<f64>() / count;

        1.0 / (mean_sq + epsilon).sqrt()
    }
}
