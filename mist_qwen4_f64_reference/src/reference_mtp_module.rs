use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::mixed_hyper_streams::MixedHyperStreams;
use crate::mtp_forward_output::MtpForwardOutput;
use crate::qwen4_f64_reference_error::Qwen4F64ReferenceError;
use crate::qwen4_reference_dimensions::Qwen4ReferenceDimensions;
use crate::qwen4_reference_math::Qwen4ReferenceMath;
use crate::reference_hyper_connection::ReferenceHyperConnection;
use crate::reference_hyper_mix::ReferenceHyperMix;
use crate::reference_matrix::ReferenceMatrix;
use crate::reference_moe_layer::ReferenceMoeLayer;
use crate::reference_qsa_layer::ReferenceQsaLayer;
use crate::reference_tensor_decoder::ReferenceTensorDecoder;
use crate::reference_weight_format::ReferenceWeightFormat;

/// Exact independent `f64` reference implementation of Qwen4's native Multi-Token Prediction module.
pub struct ReferenceMtpModule {
    dims: Qwen4ReferenceDimensions,
    embed_tokens: ReferenceMatrix,
    pre_fc_norm_embedding: Vec<f64>,
    pre_fc_norm_hidden: Vec<f64>,
    fc_embedding: ReferenceMatrix,
    fc_hidden: ReferenceMatrix,
    attn_hc: ReferenceHyperConnection,
    qsa: ReferenceQsaLayer,
    mlp_hc: ReferenceHyperConnection,
    moe: ReferenceMoeLayer,
    final_hc_mixer: ReferenceHyperMix,
    lm_head: ReferenceMatrix,
}

impl ReferenceMtpModule {
    /// Loads the 31 `mtp.*` tensors alongside shared `embed_tokens` and `lm_head` in `f64`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4F64ReferenceError`] if any tensor is unreadable, malformed, or invalid.
    pub fn load(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        dims: Qwen4ReferenceDimensions,
    ) -> Result<Self, Qwen4F64ReferenceError> {
        let vocab = dims.vocabulary_size.get() as usize;
        let hidden = dims.hidden_size.get() as usize;
        let hyper_width = dims.hyper_width();

        Ok(Self {
            embed_tokens: ReferenceMatrix::load_bf16(
                checkpoint,
                "model.language_model.embed_tokens.weight",
                vocab,
                hidden,
            )?,
            pre_fc_norm_embedding: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                "mtp.pre_fc_norm_embedding.weight",
                hidden,
            )?,
            pre_fc_norm_hidden: ReferenceTensorDecoder::decode_bf16_vector(
                checkpoint,
                "mtp.pre_fc_norm_hidden.weight",
                hyper_width,
            )?,
            fc_embedding: ReferenceMatrix::load_bf16(
                checkpoint,
                "mtp.fc_embedding.weight",
                hidden,
                hidden,
            )?,
            fc_hidden: ReferenceMatrix::load_bf16(
                checkpoint,
                "mtp.fc_hidden.weight",
                hidden,
                hidden,
            )?,
            attn_hc: ReferenceHyperConnection::load(
                checkpoint,
                "mtp.layers.0.attn_hyper_connection",
                &dims,
            )?,
            qsa: ReferenceQsaLayer::load(checkpoint, "mtp.layers.0", &dims)?,
            mlp_hc: ReferenceHyperConnection::load(
                checkpoint,
                "mtp.layers.0.mlp_hyper_connection",
                &dims,
            )?,
            moe: ReferenceMoeLayer::load(
                checkpoint,
                "mtp.layers.0",
                &dims,
                ReferenceWeightFormat::Bf16,
            )?,
            final_hc_mixer: ReferenceHyperMix::load(
                checkpoint,
                "mtp.hyper_connection_mixer",
                &dims,
            )?,
            lm_head: ReferenceMatrix::load_bf16(checkpoint, "lm_head.weight", vocab, hidden)?,
            dims,
        })
    }

    /// Evaluates one MTP forward pass over paired `(hidden_states[i], next_token_ids[i])` rows.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4F64ReferenceError`] if any token ID exceeds the vocabulary size.
    pub fn forward_sequence(
        &self,
        hidden_states: &[Vec<f64>],
        next_token_ids: &[u32],
    ) -> Result<MtpForwardOutput, Qwen4F64ReferenceError> {
        let vocab = self.dims.vocabulary_size.get() as usize;
        let hidden = self.dims.hidden_size.get() as usize;
        let streams = self.dims.hyper_connection_stream_count.get() as usize;
        let eps = self.dims.rms_norm_epsilon;

        let mut mtp_states = Vec::with_capacity(hidden_states.len().min(next_token_ids.len()));
        for (hidden_state, &next_token_id) in hidden_states.iter().zip(next_token_ids) {
            let token_index = usize::try_from(next_token_id).unwrap_or(usize::MAX);
            if token_index >= vocab {
                return Err(Qwen4F64ReferenceError::TokenOutOfVocabulary {
                    token_id: next_token_id,
                    vocabulary_size: vocab,
                });
            }
            let emb_start = token_index.saturating_mul(hidden);
            let emb_end = emb_start.saturating_add(hidden);
            let embedding = self
                .embed_tokens
                .values
                .get(emb_start..emb_end)
                .unwrap_or(&[]);
            let e_norm = Qwen4ReferenceMath::zero_centered_rms_norm(
                embedding,
                &self.pre_fc_norm_embedding,
                eps,
            );
            let e_proj = self.fc_embedding.matvec(&e_norm);
            let h_norm = Qwen4ReferenceMath::grouped_zero_centered_rms_norm(
                hidden_state,
                &self.pre_fc_norm_hidden,
                streams,
                hidden,
                eps,
            );

            let mut combined = Vec::with_capacity(self.dims.hyper_width());
            for stream in 0..streams {
                let start = stream.saturating_mul(hidden);
                let end = start.saturating_add(hidden);
                let stream_slice = h_norm.get(start..end).unwrap_or(&[]);
                let h_proj = self.fc_hidden.matvec(stream_slice);
                for (&h_val, &e_val) in h_proj.iter().zip(&e_proj) {
                    combined.push(h_val + e_val);
                }
            }
            mtp_states.push(combined);
        }

        let mut attn_inputs = Vec::with_capacity(mtp_states.len());
        let mut attn_normed = Vec::with_capacity(mtp_states.len());
        for state in &mtp_states {
            let MixedHyperStreams {
                mixed_input,
                normed_streams,
            } = self.attn_hc.mix.mix(state, &self.dims);
            attn_inputs.push(mixed_input);
            attn_normed.push(normed_streams);
        }

        let attn_outputs = self.qsa.forward(&attn_inputs, &self.dims);
        for ((state, normed), block_out) in
            mtp_states.iter_mut().zip(&attn_normed).zip(&attn_outputs)
        {
            self.attn_hc.inject(state, normed, block_out, &self.dims);
        }

        let mut mlp_inputs = Vec::with_capacity(mtp_states.len());
        let mut mlp_normed = Vec::with_capacity(mtp_states.len());
        for state in &mtp_states {
            let MixedHyperStreams {
                mixed_input,
                normed_streams,
            } = self.mlp_hc.mix.mix(state, &self.dims);
            mlp_inputs.push(mixed_input);
            mlp_normed.push(normed_streams);
        }

        let mlp_outputs = self.moe.forward(&mlp_inputs, &self.dims);
        for ((state, normed), block_out) in mtp_states.iter_mut().zip(&mlp_normed).zip(&mlp_outputs)
        {
            self.mlp_hc.inject(state, normed, block_out, &self.dims);
        }

        let logits = mtp_states
            .iter()
            .map(|state| {
                let MixedHyperStreams { mixed_input, .. } =
                    self.final_hc_mixer.mix(state, &self.dims);
                self.lm_head.matvec(&mixed_input)
            })
            .collect();

        Ok(MtpForwardOutput {
            hidden_states: mtp_states,
            logits,
        })
    }

    /// Returns the greedy argmax token ID of `lm_head @ mixed_hidden`.
    #[must_use]
    pub fn lm_head_argmax(&self, mixed_hidden: &[f64]) -> u32 {
        let logits = self.lm_head.matvec(mixed_hidden);
        logits
            .iter()
            .enumerate()
            .max_by(|&(_, left), &(_, right)| left.total_cmp(right))
            .and_then(|(index, _)| u32::try_from(index).ok())
            .unwrap_or(0)
    }
}
