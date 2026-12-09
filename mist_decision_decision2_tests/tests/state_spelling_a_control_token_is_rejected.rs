use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2_tests::tiny_decision2_prompt_encoder::tiny_decision2_prompt_encoder;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;
use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[test]
fn state_spelling_a_control_token_is_rejected() {
    let prompt_encoder = tiny_decision2_prompt_encoder().unwrap();

    assert!(matches!(
        tiny_decision2_prompt_format().render_decision_rows(
            &prompt_encoder,
            &mut MemoizingTokenizer::new(&prompt_encoder.tokenizer),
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
