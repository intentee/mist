use mist_decision_openjev::openjev_label::OpenJevLabel;
use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

#[test]
fn published_openjev_letters_are_single_tokens() {
    let tokenizer = ModelTokenizer::open(
        cached_paths_for_role(
            &Kev0_8b::default().kev_checkpoint_pin,
            CheckpointFileRole::Tokenizer,
        )
        .unwrap()
        .first()
        .unwrap(),
    )
    .unwrap();

    assert_eq!(
        OpenJevLabel::every_label(&tokenizer).unwrap(),
        ('A'..='Z')
            .chain('a'..='z')
            .map(|letter| OpenJevLabel {
                letter,
                token_id: tokenizer.token_id(&letter.to_string()).unwrap(),
            })
            .collect::<Vec<OpenJevLabel>>()
    );
}
