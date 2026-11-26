use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn published_kai_backbone_validates_against_the_architecture() {
    let kai = Decision2Kai0_6b::default();

    assert_eq!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &kai.architecture,
            &cached_paths_for_role(&kai.checkpoint_pin, CheckpointFileRole::WeightsShard).unwrap(),
        )
        .unwrap()
        .tensors
        .len(),
        310
    );
}
