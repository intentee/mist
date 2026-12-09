use mist_f64_vector_math::elementwise_sum::elementwise_sum;
use mist_transformer_decoder_tensor_inventory::decoder_layer_layout::DecoderLayerLayout;
use mist_transformer_decoder_tensor_inventory::mixture_of_experts_layout::MixtureOfExpertsLayout;
use mist_transformer_decoder_tensor_inventory::mlp_layout::MlpLayout;

use crate::reference_tensor_values::ReferenceTensorValues;
use crate::reference_transformer_error::ReferenceTransformerError;
use crate::rms_norm::RmsNorm;
use crate::swiglu_mlp::SwiGluMlp;
use crate::token_mixer::TokenMixer;

#[derive(Clone, Debug, PartialEq)]
pub struct DecoderLayer {
    pub input_layernorm: RmsNorm,
    pub token_mixer: TokenMixer,
    pub post_attention_layernorm: RmsNorm,
    pub mlp: SwiGluMlp,
}

impl DecoderLayer {
    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a tensor that is missing, or of a dimension that does not fit `usize`.
    pub fn read<TTokenMixer>(
        DecoderLayerLayout {
            input_norm,
            token_mixer,
            post_attention_norm,
            mlp,
        }: &DecoderLayerLayout<TTokenMixer>,
        read_token_mixer: &dyn Fn(
            &TTokenMixer,
            &mut ReferenceTensorValues,
        ) -> Result<TokenMixer, ReferenceTransformerError>,
        tensor_values: &mut ReferenceTensorValues,
    ) -> Result<Self, ReferenceTransformerError> {
        Ok(Self {
            input_layernorm: tensor_values.take_rms_norm(input_norm)?,
            token_mixer: read_token_mixer(token_mixer, tensor_values)?,
            post_attention_layernorm: tensor_values.take_rms_norm(post_attention_norm)?,
            mlp: match mlp {
                MlpLayout::MixtureOfExperts(MixtureOfExpertsLayout {
                    router_tensor_name, ..
                }) => Err(
                    ReferenceTransformerError::Nvfp4ExpertActivationQuantizationUnsupported {
                        router_tensor_name: router_tensor_name.clone(),
                    },
                ),
                MlpLayout::Swiglu(layout) => SwiGluMlp::read(layout, tensor_values),
            }?,
        })
    }

    #[must_use]
    pub fn forward_sequence(&self, hidden_states: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let normalized: Vec<Vec<f64>> = hidden_states
            .iter()
            .map(|hidden| self.input_layernorm.normalize(hidden))
            .collect();

        hidden_states
            .iter()
            .zip(self.token_mixer.mix_sequence(&normalized))
            .map(|(hidden, mixed)| {
                let residual = elementwise_sum(hidden, &mixed);
                let mlp_output = self
                    .mlp
                    .apply(&self.post_attention_layernorm.normalize(&residual));

                elementwise_sum(&residual, &mlp_output)
            })
            .collect()
    }
}
