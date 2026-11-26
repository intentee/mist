use mist_decision::decision_codec::DecisionCodec;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2_tests::tiny_decision2_engine::tiny_decision2_engine;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;

#[test]
fn decision2_scores_need_one_row_readout_per_question() {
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
                &[]
            ),
        Err(Decision2Error::RowReadoutCountMismatch {
            row_readout_count: 0,
            question_count: 1
        })
    ));
}
