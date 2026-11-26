use mist_decision::decision_codec::DecisionCodec;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_clef::clef_error::ClefError;
use mist_decision_clef_tests::tiny_clef_decision_engine::tiny_clef_decision_engine;

#[test]
fn question_rendering_to_no_tokens_is_rejected() {
    let tiny_clef = tiny_clef_decision_engine().unwrap();

    assert!(matches!(
        tiny_clef.decision_codec.render_decision_rows(&DecisionRequest {
                state: "s".to_owned(),
                questions: vec![DecisionQuestion { name: String::new(), instructions: String::new(), kind: DecisionQuestionKind::YesOrNo { no_description: None, yes_description: None } }],
            }
        ),
        Err(ClefError::QuestionSpanEmpty { question_name }) if question_name.is_empty()
    ));
}
