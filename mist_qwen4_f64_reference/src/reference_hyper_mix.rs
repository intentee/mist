use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::mixed_hyper_streams::MixedHyperStreams;
use crate::qwen4_f64_reference_error::Qwen4F64ReferenceError;
use crate::qwen4_reference_dimensions::Qwen4ReferenceDimensions;
use crate::qwen4_reference_math::Qwen4ReferenceMath;
use crate::reference_matrix::ReferenceMatrix;
use crate::reference_tensor_decoder::ReferenceTensorDecoder;

/// Hyper-connection stream-mixing projection weights (`hc_norm`, `input_mix_weight_down`, `input_mix_weight_up`).
pub struct ReferenceHyperMix {
    hc_norm: Vec<f64>,
    input_mix_down: ReferenceMatrix,
    input_mix_up: ReferenceMatrix,
}

impl ReferenceHyperMix {
    pub fn load(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        prefix: &str,
        dims: &Qwen4ReferenceDimensions,
    ) -> Result<Self, Qwen4F64ReferenceError> {
        let hyper_width = dims.hyper_width();
        let lowrank = dims.hyper_connection_lowrank.get() as usize;

        Ok(Self {
            hc_norm: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                &format!("{prefix}.hc_norm.weight"),
                hyper_width,
            )?,
            input_mix_down: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.input_mix_weight_down.weight"),
                lowrank,
                hyper_width,
            )?,
            input_mix_up: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.input_mix_weight_up.weight"),
                hyper_width,
                lowrank,
            )?,
        })
    }

    pub fn mix(
        &self,
        hyper_state: &[f64],
        &Qwen4ReferenceDimensions {
            hyper_connection_stream_count,
            hidden_size,
            rms_norm_epsilon,
            ..
        }: &Qwen4ReferenceDimensions,
    ) -> MixedHyperStreams {
        let streams = hyper_connection_stream_count.get() as usize;
        let hidden = hidden_size.get() as usize;
        let stream_divisor = f64::from(hyper_connection_stream_count.get());

        let normed = Qwen4ReferenceMath::grouped_zero_centered_rms_norm(
            hyper_state,
            &self.hc_norm,
            streams,
            hidden,
            rms_norm_epsilon,
        );
        let down: Vec<f64> = self
            .input_mix_down
            .matvec(&normed)
            .into_iter()
            .map(|val| Qwen4ReferenceMath::silu(val / stream_divisor))
            .collect();
        let mix_weights: Vec<f64> = self
            .input_mix_up
            .matvec(&down)
            .into_iter()
            .map(Qwen4ReferenceMath::sigmoid)
            .collect();

        let mut mixed = vec![0.0_f64; hidden];
        for stream in 0..streams {
            let base = stream.saturating_mul(hidden);
            for (col, out) in mixed.iter_mut().enumerate() {
                let idx = base.saturating_add(col);
                let mix_weight = mix_weights.get(idx).copied().unwrap_or(0.0);
                let normed_val = normed.get(idx).copied().unwrap_or(0.0);
                *out = mix_weight.mul_add(normed_val, *out);
            }
        }
        for out in &mut mixed {
            *out /= stream_divisor;
        }

        MixedHyperStreams {
            mixed_input: mixed,
            normed_streams: normed,
        }
    }
}
