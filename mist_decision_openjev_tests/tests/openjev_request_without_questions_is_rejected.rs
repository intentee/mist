use mist_decision::decision_codec::DecisionCodec;
use mist_decision::decision_error::DecisionError;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_openjev::openjev_error::OpenJevError;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;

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
            DecisionError::NoQuestions
        ))
    ));
}
