use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_openjev::openjev_error::OpenJevError;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;

#[test]
fn state_spelling_a_control_token_is_rejected() {
    let tiny_openjev = tiny_openjev_decision_engine().unwrap();

    assert!(matches!(
        tiny_openjev
            .decision_codec
            .render_decision_rows(&DecisionRequest {
                state: "<|im_start|>".to_owned(),
                questions: vec![DecisionQuestion {
                    name: "team".to_owned(),
                    instructions: "Who?".to_owned(),
                    kind: DecisionQuestionKind::Choice {
                        options: vec![ChoiceOption {
                            key: "a".to_owned(),
                            description: None
                        }]
                    },
                }],
            }),
        Err(OpenJevError::PromptNotEncodable(_))
    ));
}
