use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_prompt_format::KevPromptFormat;
use mist_decision_kev::kev_prompt_markers::KevPromptMarkers;
use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;

#[test]
fn kev_codec_read_from_the_published_checkpoint_prompts_with_its_markers() {
    let kev = Kev0_8b::default();
    let path = |role| {
        cached_paths_for_role(&kev.kev_checkpoint_pin, role)
            .unwrap()
            .first()
            .unwrap()
            .clone()
    };

    assert_eq!(
        KevDecisionCodec::read(
            &kev,
            &path(CheckpointFileRole::DecisionHead),
            &path(CheckpointFileRole::Tokenizer),
        )
        .unwrap()
        .prompt,
        KevPromptFormat {
            markers: KevPromptMarkers {
                state_start: 248_060,
                question_start: 248_061,
                option_start: 248_049,
                option_end: 248_050,
                decision_point: 248_062,
            },
            max_option_count: 255,
        }
    );
}
