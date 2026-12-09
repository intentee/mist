use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_prompt::tiny_kev_prompt;
use mist_decision_request::decision_request::DecisionRequest;
use mist_decision_request::decision_request_error::DecisionRequestError;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

#[test]
fn decision_request_without_questions_is_rejected() {
    let tokenizer = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
        .unwrap()
        .model_tokenizer;

    assert!(matches!(
        tiny_kev_prompt(&tokenizer).unwrap().render_decision_rows(
            &mut MemoizingTokenizer::new(&tokenizer),
            &DecisionRequest {
                state: "s".to_owned(),
                questions: Vec::new(),
            }
        ),
        Err(KevError::DecisionRequestInvalid(
            DecisionRequestError::NoQuestions
        ))
    ));
}
