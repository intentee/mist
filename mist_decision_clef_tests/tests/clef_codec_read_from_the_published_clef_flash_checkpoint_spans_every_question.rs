use mist_decision::decision_codec::DecisionCodec;
use mist_decision::rendered_round::RenderedRound;
use mist_decision_clef::clef_decision_codec::ClefDecisionCodec;
use mist_decision_clef_tests::decoded_clef_question_spans::DecodedClefQuestionSpans;
use mist_decision_clef_tests::decoded_spans_of_every_question_kind::decoded_spans_of_every_question_kind;
use mist_decision_clef_tests::request_with_every_question_kind::request_with_every_question_kind;
use mist_huggingface_cache_lookup_tests::cached_paths_for_role::cached_paths_for_role;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

#[test]
fn clef_codec_read_from_the_published_clef_flash_checkpoint_spans_every_question() {
    let clef_flash = ClefFlash::default();
    let paths = |role| cached_paths_for_role(&clef_flash.checkpoint_pin, role).unwrap();
    let tokenizer_path = paths(CheckpointFileRole::Tokenizer);
    let tokenizer = &ModelTokenizer::open(tokenizer_path.first().unwrap()).unwrap();
    let RenderedRound { pending_round, .. } = ClefDecisionCodec::read(
        &clef_flash,
        &paths(CheckpointFileRole::WeightsShard),
        &paths(CheckpointFileRole::DecisionHead),
        tokenizer_path.first().unwrap(),
    )
    .unwrap()
    .render_decision_rows(&request_with_every_question_kind())
    .unwrap();

    assert_eq!(
        pending_round
            .questions
            .iter()
            .map(|question_spans| {
                DecodedClefQuestionSpans::decode(
                    tokenizer,
                    &pending_round.token_ids,
                    question_spans,
                )
                .unwrap()
            })
            .collect::<Vec<DecodedClefQuestionSpans>>(),
        decoded_spans_of_every_question_kind()
    );
}
