use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2_tests::explicit_decision2_head::explicit_decision2_head;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn decision2_readout_without_a_decision_point_is_rejected() {
    assert!(matches!(
        explicit_decision2_head()
            .unwrap()
            .option_logits(&DecisionRowReadoutVectors {
                vectors: Vec::new(),
            }),
        Err(Decision2Error::DecisionPointVectorMissing {
            readout_vector_count: 0
        })
    ));
}
