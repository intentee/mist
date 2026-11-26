use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn published_kev_base_checkpoint_validates_against_the_architecture() {
    let kev = Kev0_8b::default();

    assert_eq!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &kev.architecture,
            &cached_paths_for_role(&kev.base_checkpoint_pin, CheckpointFileRole::WeightsShard)
                .unwrap(),
        )
        .unwrap()
        .tensors
        .len(),
        320
    );
}
