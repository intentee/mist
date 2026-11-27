use mist_decision::decision_codec::DecisionCodec;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2_tests::tiny_decision2_engine::tiny_decision2_engine;
use mist_decision_tests::one_yes_or_no_question_request::one_yes_or_no_question_request;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;

#[test]
fn decision2_scores_need_one_row_readout_per_question() {
    assert!(matches!(
        tiny_decision2_engine(TinyEngineDriverParts::load_byte_level())
            .unwrap()
            .decision_codec
            .advance(&one_yes_or_no_question_request(), &(), &[]),
        Err(Decision2Error::RowReadoutCountMismatch {
            row_readout_count: 0,
            question_count: 1
        })
    ));
}
