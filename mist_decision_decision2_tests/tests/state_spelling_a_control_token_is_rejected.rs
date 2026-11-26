use mist_decision::choice_option::ChoiceOption;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

#[test]
fn state_spelling_a_control_token_is_rejected() {
    assert!(matches!(
        tiny_decision2_prompt_format().render_decision_rows(
            &ModelTokenizer::new(
                &TokenizerDocument::read(&tiny_byte_level_tokenizer_path()).unwrap()
            )
            .unwrap(),
            &DecisionRequest {
                state: "<|im_start|>".to_owned(),
                questions: vec![DecisionQuestion {
                    name: "team".to_owned(),
                    instructions: "Who?".to_owned(),
                    kind: DecisionQuestionKind::Choice {
                        options: vec![
                            ChoiceOption {
                                key: "a".to_owned(),
                                description: None
                            },
                            ChoiceOption {
                                key: "b".to_owned(),
                                description: None
                            }
                        ]
                    },
                }],
            }
        ),
        Err(Decision2Error::TextNotEncodable(
            TokenizerError::AddedTokenInText { token_id: 256, .. }
        ))
    ));
}
