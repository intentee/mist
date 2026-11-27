use mist_decision::decision_codec::DecisionCodec;
use mist_decision::decision_error::DecisionError;
use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_decision_codec::tiny_kev_decision_codec;
use mist_decision_rows::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_decision_tests::one_yes_or_no_question_request::one_yes_or_no_question_request;

#[test]
fn non_finite_hidden_state_fails_the_answer() {
    assert!(matches!(
        tiny_kev_decision_codec().unwrap().advance(
            &one_yes_or_no_question_request(),
            &(),
            &[DecisionRowReadoutVectors {
                vectors: vec![vec![f64::NAN, 0.0], vec![0.0, 1.0], vec![1.0, 2.0]],
            }]
        ),
        Err(KevError::QuestionScoresInvalid(DecisionError::OptionScoreNotFinite {
            question_name,
            option_index: 0,
            score,
        })) if question_name == "angry" && score.is_nan()
    ));
}
