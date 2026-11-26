use mist_decision::decision_codec::DecisionCodec;
use mist_decision::decision_error::DecisionError;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2_tests::tiny_decision2_engine::tiny_decision2_engine;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;

#[test]
fn decision2_non_finite_hidden_state_fails_the_question() {
    assert!(matches!(
        tiny_decision2_engine(TinyEngineDriverParts::load_byte_level())
            .unwrap()
            .decision_codec
            .advance(
                &DecisionRequest {
                    state: "s".to_owned(),
                    questions: vec![DecisionQuestion {
                        name: "angry".to_owned(),
                        instructions: "Mad?".to_owned(),
                        kind: DecisionQuestionKind::YesOrNo {
                            no_description: None,
                            yes_description: None,
                        },
                    }],
                },
                &(),
                &[DecisionRowReadoutVectors {
                    vectors: vec![vec![f64::NAN; 8], vec![0.0; 8], vec![1.0; 8]],
                }]
            ),
        Err(Decision2Error::QuestionScoresInvalid(
            DecisionError::OptionScoreNotFinite {
                option_index: 0,
                ..
            }
        ))
    ));
}
