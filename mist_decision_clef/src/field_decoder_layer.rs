use mist_vector_operations::elementwise_sum::elementwise_sum;
use mist_vector_operations::layer_norm::LayerNorm;

use crate::clef_attention_keys_and_values::ClefAttentionKeysAndValues;
use crate::clef_feedforward::ClefFeedforward;
use crate::multi_head_attention::MultiHeadAttention;
use crate::self_attention::SelfAttention;

pub struct FieldDecoderLayer {
    pub self_attention_norm: LayerNorm,
    pub self_attention: SelfAttention,
    pub cross_attention_norm: LayerNorm,
    pub cross_attention: MultiHeadAttention,
    pub feedforward_norm: LayerNorm,
    pub feedforward: ClefFeedforward,
}

impl FieldDecoderLayer {
    pub fn decode(
        &self,
        fields: &[Vec<f64>],
        ClefAttentionKeysAndValues { keys, values }: &ClefAttentionKeysAndValues,
    ) -> Vec<Vec<f64>> {
        let self_attention_input: Vec<Vec<f64>> = fields
            .iter()
            .map(|field| self.self_attention_norm.normalize(field))
            .collect();
        let attended_fields: Vec<Vec<f64>> = fields
            .iter()
            .zip(self.self_attention.attend(&self_attention_input))
            .map(|(field, attended)| elementwise_sum(field, &attended))
            .collect();
        let cross_attention_input: Vec<Vec<f64>> = attended_fields
            .iter()
            .map(|field| self.cross_attention_norm.normalize(field))
            .collect();

        attended_fields
            .iter()
            .zip(
                self.cross_attention
                    .attend(&cross_attention_input, keys, values),
            )
            .map(|(field, read)| {
                let read_field = elementwise_sum(field, &read);
                let refined = self
                    .feedforward
                    .apply(&self.feedforward_norm.normalize(&read_field));

                elementwise_sum(&read_field, &refined)
            })
            .collect()
    }
}
