use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::mixed_hyper_streams::MixedHyperStreams;
use crate::qwen4_f64_reference_error::Qwen4F64ReferenceError;
use crate::qwen4_reference_dimensions::Qwen4ReferenceDimensions;
use crate::qwen4_reference_precision::Qwen4ReferencePrecision;
use crate::reference_attention_layer::ReferenceAttentionLayer;
use crate::reference_gdn_layer::ReferenceGdnLayer;
use crate::reference_hyper_connection::ReferenceHyperConnection;
use crate::reference_moe_layer::ReferenceMoeLayer;
use crate::reference_ple_layer::ReferencePleLayer;
use crate::reference_qsa_layer::ReferenceQsaLayer;

/// One complete Qwen4 decoder layer (optional PLE + Attention HC + GDN/QSA + MLP HC + `MoE`).
pub struct ReferenceDecoderLayer {
    ple: Option<ReferencePleLayer>,
    attn_hc: ReferenceHyperConnection,
    attention: ReferenceAttentionLayer,
    mlp_hc: ReferenceHyperConnection,
    moe: ReferenceMoeLayer,
}

impl ReferenceDecoderLayer {
    pub fn load(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        layer_index: u32,
        dims: &Qwen4ReferenceDimensions,
        precision: Qwen4ReferencePrecision,
    ) -> Result<Self, Qwen4F64ReferenceError> {
        let layer_prefix = format!("model.language_model.layers.{layer_index}");
        let ple = if layer_index == dims.ple_layer_index {
            Some(ReferencePleLayer::load(
                checkpoint,
                &layer_prefix,
                dims,
                precision,
            )?)
        } else {
            None
        };
        let attention = if dims.is_qsa_layer(layer_index) {
            ReferenceAttentionLayer::Qsa(ReferenceQsaLayer::load(checkpoint, &layer_prefix, dims)?)
        } else {
            ReferenceAttentionLayer::Gdn(ReferenceGdnLayer::load(checkpoint, &layer_prefix, dims)?)
        };

        Ok(Self {
            ple,
            attn_hc: ReferenceHyperConnection::load(
                checkpoint,
                &format!("{layer_prefix}.attn_hyper_connection"),
                dims,
            )?,
            attention,
            mlp_hc: ReferenceHyperConnection::load(
                checkpoint,
                &format!("{layer_prefix}.mlp_hyper_connection"),
                dims,
            )?,
            moe: ReferenceMoeLayer::load(checkpoint, &layer_prefix, dims, precision)?,
        })
    }

    pub fn forward(
        &self,
        token_ids: &[u32],
        hyper_states: &mut [Vec<f64>],
        dims: &Qwen4ReferenceDimensions,
    ) -> Result<(), Qwen4F64ReferenceError> {
        if let Some(ple) = &self.ple {
            ple.apply(token_ids, hyper_states, dims)?;
        }

        let mut attn_inputs = Vec::with_capacity(hyper_states.len());
        let mut attn_normed = Vec::with_capacity(hyper_states.len());
        for state in hyper_states.iter() {
            let MixedHyperStreams {
                mixed_input,
                normed_streams,
            } = self.attn_hc.mix.mix(state, dims);
            attn_inputs.push(mixed_input);
            attn_normed.push(normed_streams);
        }

        let attn_outputs = self.attention.forward(&attn_inputs, dims);
        for ((state, normed), block_out) in
            hyper_states.iter_mut().zip(&attn_normed).zip(&attn_outputs)
        {
            self.attn_hc.inject(state, normed, block_out, dims);
        }

        let mut mlp_inputs = Vec::with_capacity(hyper_states.len());
        let mut mlp_normed = Vec::with_capacity(hyper_states.len());
        for state in hyper_states.iter() {
            let MixedHyperStreams {
                mixed_input,
                normed_streams,
            } = self.mlp_hc.mix.mix(state, dims);
            mlp_inputs.push(mixed_input);
            mlp_normed.push(normed_streams);
        }

        let mlp_outputs = self.moe.forward(&mlp_inputs, dims);
        for ((state, normed), block_out) in
            hyper_states.iter_mut().zip(&mlp_normed).zip(&mlp_outputs)
        {
            self.mlp_hc.inject(state, normed, block_out, dims);
        }

        Ok(())
    }
}
