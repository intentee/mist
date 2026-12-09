use mist_decision_clef::clef_error::ClefError;
use mist_decision_clef_tests::tiny_clef_decision_engine::tiny_clef_decision_engine;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_request::decision_request::DecisionRequest;
use mist_decision_request::decision_request_error::DecisionRequestError;

#[test]
fn clef_request_without_questions_is_rejected() {
    let tiny_clef = tiny_clef_decision_engine().unwrap();

    assert!(matches!(
        tiny_clef
            .decision_codec
            .render_decision_rows(&DecisionRequest {
                state: "s".to_owned(),
                questions: Vec::new(),
            }),
        Err(ClefError::DecisionRequestInvalid(
            DecisionRequestError::NoQuestions
        ))
    ));
}
