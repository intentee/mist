use std::slice;

use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

#[test]
fn synthetic_nvfp4_shard_validates_against_its_architecture() {
    let architecture = tiny_nvfp4_qwen3_5_architecture();
    let shard = WrittenShard::write(
        &SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&architecture)
            .unwrap(),
    )
    .unwrap();

    assert_eq!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &architecture,
            slice::from_ref(&shard.path)
        )
        .unwrap()
        .tensors
        .len(),
        103
    );
}
