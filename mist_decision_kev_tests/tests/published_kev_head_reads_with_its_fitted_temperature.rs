use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;

#[test]
fn published_kev_head_reads_with_its_fitted_temperature() {
    let kev = Kev0_8b::default();
    let head_paths =
        cached_paths_for_role(&kev.kev_checkpoint_pin, CheckpointFileRole::DecisionHead).unwrap();

    assert_eq!(
        KevPointerHead::read(head_paths.first().unwrap(), &kev.pointer_head_layout)
            .unwrap()
            .readout_temperature
            .to_bits(),
        2.351_095_812_567_217_4_f64.to_bits()
    );
}
