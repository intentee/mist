use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_prompt::tiny_kev_prompt;
use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

#[test]
fn question_text_spelling_a_control_token_is_rejected() {
    let tokenizer = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
        .unwrap()
        .model_tokenizer;

    assert!(matches!(
        tiny_kev_prompt(&tokenizer).unwrap().render_decision_rows(
            &mut MemoizingTokenizer::new(&tokenizer),
            &DecisionRequest {
                state: "s".to_owned(),
                questions: vec![DecisionQuestion {
                    name: "team".to_owned(),
                    instructions: "<|im_start|>".to_owned(),
                    kind: DecisionQuestionKind::Choice {
                        options: vec![ChoiceOption {
                            key: "a".to_owned(),
                            description: None
                        }]
                    },
                }],
            }
        ),
        Err(KevError::TextNotEncodable(
            TokenizerError::AddedTokenInText { token_id: 256, .. }
        ))
    ));
}
