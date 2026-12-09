use mist_decision_decision2_tests::explicit_decision2_head::explicit_decision2_head;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn decision2_head_adds_its_bilinear_and_gated_scores() {
    assert_eq!(
        explicit_decision2_head()
            .unwrap()
            .option_logits(&DecisionRowReadoutVectors {
                vectors: vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.0, 1.0]],
            })
            .unwrap(),
        vec![4.0, 1.0]
    );
}
