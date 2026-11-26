use mist_decision::decision_codec::DecisionCodec;
use mist_decision::rendered_round::RenderedRound;
use mist_decision_clef::clef_question_kind::ClefQuestionKind;
use mist_decision_clef_tests::decoded_clef_question_spans::DecodedClefQuestionSpans;
use mist_decision_clef_tests::request_with_every_question_kind::request_with_every_question_kind;
use mist_decision_clef_tests::tiny_clef_decision_engine::tiny_clef_decision_engine;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

#[test]
fn clef_question_spans_cover_the_instructions_and_options_of_every_question() {
    let tiny_clef = tiny_clef_decision_engine().unwrap();
    let tokenizer = &ModelTokenizer::open(&tiny_byte_level_tokenizer_path()).unwrap();
    let RenderedRound { pending_round, .. } = tiny_clef
        .decision_codec
        .render_decision_rows(&request_with_every_question_kind())
        .unwrap();

    assert_eq!(
        pending_round
            .questions
            .iter()
            .map(|question_spans| {
                DecodedClefQuestionSpans::decode(tokenizer, &pending_round.token_ids, question_spans).unwrap()
            })
            .collect::<Vec<DecodedClefQuestionSpans>>(),
        vec![
            DecodedClefQuestionSpans {
                kind: ClefQuestionKind::Choice,
                question_text: "Who?".to_owned(),
                option_texts: vec![
                    "{\"option_id\":\"billing\"}".to_owned(),
                    "{\"description\":\"parcels\",\"option_id\":\"shipping\"}".to_owned(),
                ],
                option_request_indices: vec![1, 0],
            },
            DecodedClefQuestionSpans {
                kind: ClefQuestionKind::YesOrNo,
                question_text: "angry".to_owned(),
                option_texts: vec![
                    "{\"description\":\"loud\",\"option_id\":\"true\"}".to_owned(),
                    "{\"description\":\"The proposition is false or the answer is no.\",\"option_id\":\"false\"}".to_owned(),
                ],
                option_request_indices: vec![1, 0],
            },
            DecodedClefQuestionSpans {
                kind: ClefQuestionKind::Score,
                question_text: "When?".to_owned(),
                option_texts: vec![
                    "{\"description\":\"low\",\"option_id\":\"0\"}".to_owned(),
                    "{\"description\":\"high\",\"option_id\":\"1\"}".to_owned(),
                ],
                option_request_indices: vec![0, 1],
            },
        ]
    );
}
