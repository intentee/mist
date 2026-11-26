use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b::Decision2Eos0_8b;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn published_eos_backbone_validates_against_the_architecture() {
    let eos = Decision2Eos0_8b::default();

    assert_eq!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &eos.architecture,
            &cached_paths_for_role(&eos.checkpoint_pin, CheckpointFileRole::WeightsShard).unwrap(),
        )
        .unwrap()
        .tensors
        .len(),
        320
    );
}
