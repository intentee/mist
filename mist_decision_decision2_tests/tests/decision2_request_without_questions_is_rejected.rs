use mist_decision::decision_error::DecisionError;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2_tests::tiny_decision2_prompt_encoder::tiny_decision2_prompt_encoder;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;

#[test]
fn decision2_request_without_questions_is_rejected() {
    assert!(matches!(
        tiny_decision2_prompt_format().render_decision_rows(
            &tiny_decision2_prompt_encoder().unwrap(),
            &DecisionRequest {
                state: "s".to_owned(),
                questions: Vec::new(),
            }
        ),
        Err(Decision2Error::DecisionRequestInvalid(
            DecisionError::NoQuestions
        ))
    ));
}
