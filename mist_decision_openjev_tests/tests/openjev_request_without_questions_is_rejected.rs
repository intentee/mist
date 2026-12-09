use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_openjev::openjev_error::OpenJevError;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_request::decision_request::DecisionRequest;
use mist_decision_request::decision_request_error::DecisionRequestError;

#[test]
fn openjev_request_without_questions_is_rejected() {
    let tiny_openjev = tiny_openjev_decision_engine().unwrap();

    assert!(matches!(
        tiny_openjev
            .decision_codec
            .render_decision_rows(&DecisionRequest {
                state: "s".to_owned(),
                questions: Vec::new(),
            }),
        Err(OpenJevError::DecisionRequestInvalid(
            DecisionRequestError::NoQuestions
        ))
    ));
}
