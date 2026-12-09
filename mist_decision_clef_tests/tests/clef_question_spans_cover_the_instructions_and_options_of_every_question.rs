use mist_decision_clef_tests::decoded_clef_question_spans::DecodedClefQuestionSpans;
use mist_decision_clef_tests::decoded_spans_of_every_question_kind::decoded_spans_of_every_question_kind;
use mist_decision_clef_tests::request_with_every_question_kind::request_with_every_question_kind;
use mist_decision_clef_tests::tiny_clef_decision_engine::tiny_clef_decision_engine;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

#[test]
fn clef_question_spans_cover_the_instructions_and_options_of_every_question() {
    let tiny_clef = tiny_clef_decision_engine().unwrap();
    let tokenizer = &OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
        .unwrap()
        .model_tokenizer;
    let RenderedRound { pending_round, .. } = tiny_clef
        .decision_codec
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
