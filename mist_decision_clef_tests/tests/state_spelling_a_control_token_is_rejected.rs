use mist_decision_clef::clef_error::ClefError;
use mist_decision_clef_tests::tiny_clef_decision_engine::tiny_clef_decision_engine;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;

#[test]
fn state_spelling_a_control_token_is_rejected() {
    let tiny_clef = tiny_clef_decision_engine().unwrap();

    assert!(matches!(
        tiny_clef
            .decision_codec
            .render_decision_rows(&DecisionRequest {
                state: "<|im_start|>".to_owned(),
                questions: vec![DecisionQuestion {
                    name: "angry".to_owned(),
                    instructions: "Mad?".to_owned(),
                    kind: DecisionQuestionKind::YesOrNo {
                        no_description: None,
                        yes_description: None
                    }
                }],
            }),
        Err(ClefError::TextNotEncodable(_))
    ));
}
