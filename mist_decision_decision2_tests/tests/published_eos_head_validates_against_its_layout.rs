use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b::Decision2Eos0_8b;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn published_eos_head_validates_against_its_layout() {
    let eos = Decision2Eos0_8b::default();

    assert_eq!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &eos.head_layout,
            &cached_paths_for_role(&eos.checkpoint_pin, CheckpointFileRole::DecisionHead).unwrap(),
        )
        .unwrap()
        .tensors
        .len(),
        10
    );
}
