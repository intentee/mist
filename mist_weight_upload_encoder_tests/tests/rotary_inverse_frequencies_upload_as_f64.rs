use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::num::NonZeroU32;

use mist_cuda_arena_layout::weight_upload_source::WeightUploadSource;
use mist_rotary_inverse_frequencies::rotary_inverse_frequencies::RotaryInverseFrequencies;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_transformer_decoder_tensor_inventory::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;

#[test]
fn rotary_inverse_frequencies_upload_as_f64() {
    assert_eq!(
        WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
            .encoded(
                &WeightUploadSource::RotaryInverseFrequencies(RotaryPositionEmbeddingLayout {
                    base: 10_000.0,
                    rotated_dimensions_per_head: NonZeroU32::new(4).unwrap(),
                }),
                16,
                &ValidatedSafetensorsCheckpoint {
                    tensors: BTreeMap::new(),
                },
                &mut BTreeMap::new(),
            )
            .unwrap(),
        RotaryInverseFrequencies::new(10_000.0, 4)
            .values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>()
    );
}
