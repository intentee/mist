use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_decision_codec::tiny_kev_decision_codec;
use mist_decision_request_fixtures::one_yes_or_no_question_request::one_yes_or_no_question_request;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn readout_vector_of_another_width_fails_the_answer() {
    assert!(matches!(
        tiny_kev_decision_codec().unwrap().advance(
            &one_yes_or_no_question_request(),
            &(),
            &[DecisionRowReadoutVectors {
                vectors: vec![vec![0.0, 1.0, 2.0], vec![0.0, 1.0], vec![1.0, 2.0]],
            }]
        ),
        Err(KevError::ReadoutVectorWidthMismatch {
            expected_width: 2,
            actual_width: 3
        })
    ));
}
