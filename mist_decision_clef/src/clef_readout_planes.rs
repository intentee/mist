use crate::clef_attention_keys_and_values::ClefAttentionKeysAndValues;
use crate::clef_error::ClefError;
use crate::clef_head_layout::ClefHeadLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct ClefReadoutPlanes {
    pub normalized_hidden_states: Vec<Vec<f64>>,
    pub evidence_routing_layer_keys_and_values: Vec<ClefAttentionKeysAndValues>,
    pub field_decoder_layer_keys_and_values: Vec<ClefAttentionKeysAndValues>,
}

impl ClefReadoutPlanes {
    pub fn of_readout_vectors(
        readout_vectors: &[Vec<f64>],
        &ClefHeadLayout {
            hidden_dimension,
            width,
            evidence_routing_layer_count,
            field_decoder_layer_count,
            ..
        }: &ClefHeadLayout,
        readout_width: usize,
    ) -> Result<Self, ClefError> {
        let hidden_dimension = usize::from(hidden_dimension.get());
        let width = usize::from(width.get());
        let routing_layer_count = usize::from(evidence_routing_layer_count);
        let layer_count =
            routing_layer_count.saturating_add(usize::from(field_decoder_layer_count));

        readout_vectors
            .iter()
            .find(|readout_vector| readout_vector.len() != readout_width)
            .map_or(Ok(()), |readout_vector| {
                Err(ClefError::ReadoutVectorWidthMismatch {
                    expected_width: readout_width,
                    actual_width: readout_vector.len(),
                })
            })
            .map(|()| {
                let mut normalized_hidden_states = Vec::with_capacity(readout_vectors.len());
                let mut layer_keys_and_values =
                    vec![ClefAttentionKeysAndValues::default(); layer_count];

                for readout_vector in readout_vectors {
                    let mut values = readout_vector.iter().copied();

                    normalized_hidden_states.push(values.by_ref().take(hidden_dimension).collect());

                    for keys_and_values in &mut layer_keys_and_values {
                        keys_and_values
                            .keys
                            .push(values.by_ref().take(width).collect());
                        keys_and_values
                            .values
                            .push(values.by_ref().take(width).collect());
                    }
                }

                let field_decoder_layer_keys_and_values =
                    layer_keys_and_values.split_off(routing_layer_count);

                Self {
                    normalized_hidden_states,
                    evidence_routing_layer_keys_and_values: layer_keys_and_values,
                    field_decoder_layer_keys_and_values,
                }
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU16;

    use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

    use super::ClefReadoutPlanes;
    use crate::clef_error::ClefError;
    use crate::clef_head_layout::ClefHeadLayout;

    #[test]
    fn readout_vector_of_another_width_is_rejected() {
        assert!(matches!(
            ClefReadoutPlanes::of_readout_vectors(
                &[vec![0.0; 5]],
                &ClefHeadLayout {
                    hidden_dimension: NonZeroU16::new(2).unwrap(),
                    width: NonZeroU16::MIN,
                    evidence_routing_layer_count: 1,
                    field_decoder_layer_count: 1,
                    attention_head_count: NonZeroU16::MIN,
                    feedforward_width: NonZeroU16::MIN,
                    layer_norm_epsilon: 1e-5,
                    dtype: &Bf16Dtype,
                },
                6,
            ),
            Err(ClefError::ReadoutVectorWidthMismatch {
                expected_width: 6,
                actual_width: 5,
            })
        ));
    }
}
