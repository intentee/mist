use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::question_scores_error::QuestionScoresError;
use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_decision_codec::tiny_kev_decision_codec;
use mist_decision_request_fixtures::one_yes_or_no_question_request::one_yes_or_no_question_request;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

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
        Err(KevError::QuestionScoresInvalid(QuestionScoresError::OptionScoreNotFinite {
            question_name,
            option_index: 0,
            score,
        })) if question_name == "angry" && score.is_nan()
    ));
}
