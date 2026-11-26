use mist_huggingface_cache_lookup_tests::cached_qwen3_5_0_8b_paths_for_role::cached_qwen3_5_0_8b_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn published_shard_headers_validate_against_the_architecture() {
    assert_eq!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            Qwen3_5_0_8b::default().architecture(),
            &cached_qwen3_5_0_8b_paths_for_role(CheckpointFileRole::WeightsShard).unwrap()
        )
        .unwrap()
        .tensors
        .len(),
        320
    );
}
