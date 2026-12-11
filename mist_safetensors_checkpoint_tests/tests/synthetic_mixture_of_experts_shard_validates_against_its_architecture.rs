use std::slice;

use mist_decoder_layout_fixtures::tiny_moe_nvfp4_decoder::tiny_moe_nvfp4_decoder;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

#[test]
fn synthetic_mixture_of_experts_shard_validates_against_its_architecture() {
    let tensor_schemas = tiny_moe_nvfp4_decoder()
        .decoder_layout_and_tensor_schemas()
        .unwrap()
        .tensor_schemas;
    let expected_consumed_count = tensor_schemas.consumed.entries.len();
    let shard = WrittenShard::write(
        &SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&tensor_schemas)
            .unwrap(),
    )
    .unwrap();

    assert_eq!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &tensor_schemas,
            slice::from_ref(&shard.path)
        )
        .unwrap()
        .tensors
        .len(),
        expected_consumed_count
    );
}
