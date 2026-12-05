use std::slice;

use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_moe_tests::tiny_qwen3_5_moe_architecture::tiny_qwen3_5_moe_architecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

#[test]
fn synthetic_mixture_of_experts_shard_validates_against_its_architecture() {
    let tensor_schemas = tiny_qwen3_5_moe_architecture()
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .tensor_schemas;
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
        303
    );
}
