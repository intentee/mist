use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[test]
fn published_kev_adapter_validates_against_its_layout() {
    let kev = Kev0_8b::default();

    assert_eq!(
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &kev.lora_layout
                .lora_adapter_layout(&kev.architecture)
                .unwrap(),
            &cached_paths_for_role(
                &kev.kev_checkpoint_pin,
                CheckpointFileRole::LoraAdapterShard
            )
            .unwrap(),
        )
        .unwrap()
        .tensors
        .len(),
        372
    );
}
