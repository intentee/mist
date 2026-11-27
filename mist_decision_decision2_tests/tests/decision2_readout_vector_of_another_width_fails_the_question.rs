use mist_decision::decision_codec::DecisionCodec;
use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2_tests::tiny_decision2_engine::tiny_decision2_engine;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decision_tests::one_yes_or_no_question_request::one_yes_or_no_question_request;
use mist_engine_driver_tests::tiny_engine_driver_parts::TinyEngineDriverParts;

#[test]
fn decision2_readout_vector_of_another_width_fails_the_question() {
    assert!(matches!(
        tiny_decision2_engine(TinyEngineDriverParts::load_byte_level())
            .unwrap()
            .decision_codec
            .advance(
                &one_yes_or_no_question_request(),
                &(),
                &[DecisionRowReadoutVectors {
                    vectors: vec![vec![0.0; 7], vec![0.0; 8], vec![1.0; 8]],
                }]
            ),
        Err(Decision2Error::ReadoutVectorWidthMismatch {
            expected_width: 8,
            actual_width: 7
        })
    ));
}
