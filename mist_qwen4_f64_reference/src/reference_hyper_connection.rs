use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::qwen4_f64_reference_error::Qwen4F64ReferenceError;
use crate::qwen4_reference_dimensions::Qwen4ReferenceDimensions;
use crate::qwen4_reference_math::Qwen4ReferenceMath;
use crate::reference_hyper_mix::ReferenceHyperMix;
use crate::reference_matrix::ReferenceMatrix;

/// Full hyper-connection block combining stream mixing and scaled residual injection.
pub struct ReferenceHyperConnection {
    pub mix: ReferenceHyperMix,
    block_inject: ReferenceMatrix,
}

impl ReferenceHyperConnection {
    pub fn load(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        prefix: &str,
        dims: &Qwen4ReferenceDimensions,
    ) -> Result<Self, Qwen4F64ReferenceError> {
        Ok(Self {
            mix: ReferenceHyperMix::load(checkpoint, prefix, dims)?,
            block_inject: ReferenceMatrix::load_bf16(
                checkpoint,
                &format!("{prefix}.block_inject_weight.weight"),
                dims.hyper_connection_stream_count.get() as usize,
                dims.hyper_width(),
            )?,
        })
    }

    pub fn inject(
        &self,
        hyper_state: &mut [f64],
        normed_streams: &[f64],
        block_output: &[f64],
        &Qwen4ReferenceDimensions {
            hyper_connection_stream_count,
            hidden_size,
            ..
        }: &Qwen4ReferenceDimensions,
    ) {
        let streams = hyper_connection_stream_count.get() as usize;
        let hidden = hidden_size.get() as usize;
        let stream_divisor = f64::from(hyper_connection_stream_count.get());

        let inject_weights: Vec<f64> = self
            .block_inject
            .matvec(normed_streams)
            .into_iter()
            .map(|logit| 2.0 * Qwen4ReferenceMath::sigmoid(logit / stream_divisor))
            .collect();

        for stream in 0..streams {
            let weight = inject_weights.get(stream).copied().unwrap_or(0.0);
            let base = stream.saturating_mul(hidden);
            for (col, &val) in block_output.iter().enumerate() {
                if let Some(slot) = hyper_state.get_mut(base.saturating_add(col)) {
                    *slot = weight.mul_add(val, *slot);
                }
            }
        }
    }
}
