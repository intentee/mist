use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_prompt::tiny_kev_prompt;
use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

#[test]
fn question_with_more_options_than_kev_scores_is_rejected() {
    let tokenizer = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
        .unwrap()
        .model_tokenizer;

    assert!(matches!(
        tiny_kev_prompt(&tokenizer).unwrap().render_decision_rows(&mut MemoizingTokenizer::new(&tokenizer), &DecisionRequest {
            state: "s".to_owned(),
            questions: vec![DecisionQuestion {
                name: "team".to_owned(),
                instructions: "Who?".to_owned(),
                kind: DecisionQuestionKind::Choice { options: vec![ChoiceOption { key: "a".to_owned(), description: None }, ChoiceOption { key: "b".to_owned(), description: None }, ChoiceOption { key: "c".to_owned(), description: None }, ChoiceOption { key: "d".to_owned(), description: None }] },
            }],
        }),
        Err(KevError::QuestionOptionCountExceeded { question_name, option_count: 4, max_option_count: 3 }) if question_name == "team"
    ));
}
