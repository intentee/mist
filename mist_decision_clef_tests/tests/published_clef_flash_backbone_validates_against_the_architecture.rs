use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn published_clef_flash_backbone_validates_against_the_architecture() {
    let clef_flash = ClefFlash::default();

    assert_eq!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &clef_flash.architecture,
            &cached_paths_for_role(&clef_flash.checkpoint_pin, CheckpointFileRole::WeightsShard)
                .unwrap(),
        )
        .unwrap()
        .tensors
        .len(),
        427
    );
}
