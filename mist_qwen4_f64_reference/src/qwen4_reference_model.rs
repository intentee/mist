use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::mixed_hyper_streams::MixedHyperStreams;
use crate::qwen4_f64_reference_error::Qwen4F64ReferenceError;
use crate::qwen4_reference_dimensions::Qwen4ReferenceDimensions;
use crate::reference_decoder_layer::ReferenceDecoderLayer;
use crate::reference_hyper_mix::ReferenceHyperMix;
use crate::reference_matrix::ReferenceMatrix;
use crate::reference_weight_format::ReferenceWeightFormat;

/// Exact independent `f64` reference implementation of the Qwen4 decoder stack.
pub struct Qwen4ReferenceModel {
    dims: Qwen4ReferenceDimensions,
    embed_tokens: ReferenceMatrix,
    layers: Vec<ReferenceDecoderLayer>,
    final_hc_mixer: ReferenceHyperMix,
    lm_head: ReferenceMatrix,
}

impl Qwen4ReferenceModel {
    /// Loads a Qwen4 safetensors checkpoint into `f64` weights for exact mathematical reference evaluation.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4F64ReferenceError`] if any tensor is unreadable, malformed, or invalid.
    pub fn load(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        dims: Qwen4ReferenceDimensions,
        weight_format: ReferenceWeightFormat,
    ) -> Result<Self, Qwen4F64ReferenceError> {
        let vocab = dims.vocabulary_size.get() as usize;
        let hidden = dims.hidden_size.get() as usize;

        let embed_tokens = ReferenceMatrix::load_bf16(
            checkpoint,
            "model.language_model.embed_tokens.weight",
            vocab,
            hidden,
        )?;
        let mut layers = Vec::with_capacity(dims.layer_count.get() as usize);
        for layer_idx in 0..dims.layer_count.get() {
            layers.push(ReferenceDecoderLayer::load(
                checkpoint,
                layer_idx,
                &dims,
                weight_format,
            )?);
        }
        let final_hc_mixer = ReferenceHyperMix::load(
            checkpoint,
            "model.language_model.hyper_connection_mixer",
            &dims,
        )?;
        let lm_head = ReferenceMatrix::load_bf16(checkpoint, "lm_head.weight", vocab, hidden)?;

        Ok(Self {
            dims,
            embed_tokens,
            layers,
            final_hc_mixer,
            lm_head,
        })
    }

    /// Evaluates the backbone decoder layers in `f64` and returns pre-mixer hyper-states `[seq_len][hyper_width]`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4F64ReferenceError`] if any token ID exceeds the vocabulary size or n-gram hashing fails.
    pub fn forward_sequence_hidden_states(
        &self,
        token_ids: &[u32],
    ) -> Result<Vec<Vec<f64>>, Qwen4F64ReferenceError> {
        let vocab = self.dims.vocabulary_size.get() as usize;
        let hidden = self.dims.hidden_size.get() as usize;
        let streams = self.dims.hyper_connection_stream_count.get() as usize;

        let mut hyper_states: Vec<Vec<f64>> = Vec::with_capacity(token_ids.len());
        for &token_id in token_ids {
            let token_index = usize::try_from(token_id).unwrap_or(usize::MAX);
            if token_index >= vocab {
                return Err(Qwen4F64ReferenceError::TokenOutOfVocabulary {
                    token_id,
                    vocabulary_size: vocab,
                });
            }
            let start = token_index.saturating_mul(hidden);
            let end = start.saturating_add(hidden);
            let embedding = self.embed_tokens.values.get(start..end).unwrap_or(&[]);
            let mut expanded = Vec::with_capacity(self.dims.hyper_width());
            for _ in 0..streams {
                expanded.extend_from_slice(embedding);
            }
            hyper_states.push(expanded);
        }

        for layer in &self.layers {
            layer.forward(token_ids, &mut hyper_states, &self.dims)?;
        }
        Ok(hyper_states)
    }

    /// Evaluates the full Qwen4 forward pass in `f64` and returns exact logits `[seq_len][vocab_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4F64ReferenceError`] if any token ID exceeds the vocabulary size or n-gram hashing fails.
    pub fn forward_sequence_logits(
        &self,
        token_ids: &[u32],
    ) -> Result<Vec<Vec<f64>>, Qwen4F64ReferenceError> {
        self.forward_sequence_hidden_states(token_ids)
            .map(|hyper_states| {
                hyper_states
                    .iter()
                    .map(|state| {
                        let MixedHyperStreams { mixed_input, .. } =
                            self.final_hc_mixer.mix(state, &self.dims);
                        self.lm_head.matvec(&mixed_input)
                    })
                    .collect()
            })
    }
}
