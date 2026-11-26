use mist_decision_kev::kev_prompt_markers::KevPromptMarkers;
use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

#[test]
fn published_kev_tokenizer_holds_every_prompt_marker() {
    let tokenizer_paths = cached_paths_for_role(
        &Kev0_8b::default().kev_checkpoint_pin,
        CheckpointFileRole::Tokenizer,
    )
    .unwrap();

    assert_eq!(
        KevPromptMarkers::from_tokenizer(
            &ModelTokenizer::open(tokenizer_paths.first().unwrap()).unwrap()
        )
        .unwrap(),
        KevPromptMarkers {
            state_start: 248_060,
            question_start: 248_061,
            option_start: 248_049,
            option_end: 248_050,
            decision_point: 248_062,
        }
    );
}
