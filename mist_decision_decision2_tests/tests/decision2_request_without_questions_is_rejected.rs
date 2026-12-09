use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2_tests::tiny_decision2_prompt_encoder::tiny_decision2_prompt_encoder;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;
use mist_decision_request::decision_request::DecisionRequest;
use mist_decision_request::decision_request_error::DecisionRequestError;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;

#[test]
fn decision2_request_without_questions_is_rejected() {
    let prompt_encoder = tiny_decision2_prompt_encoder().unwrap();

    assert!(matches!(
        tiny_decision2_prompt_format().render_decision_rows(
            &prompt_encoder,
            &mut MemoizingTokenizer::new(&prompt_encoder.tokenizer),
            &DecisionRequest {
                state: "s".to_owned(),
                questions: Vec::new(),
            }
        ),
        Err(Decision2Error::DecisionRequestInvalid(
            DecisionRequestError::NoQuestions
        ))
    ));
}
