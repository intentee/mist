use mist_decision_decision2::decision2_error::Decision2Error;
use mist_decision_decision2_tests::tiny_decision2_engine::tiny_decision2_engine;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::question_scores_error::QuestionScoresError;
use mist_decision_request_fixtures::one_yes_or_no_question_request::one_yes_or_no_question_request;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn decision2_non_finite_hidden_state_fails_the_question() {
    assert!(matches!(
        tiny_decision2_engine(TinyEngineThreadParts::load_byte_level())
            .unwrap()
            .decision_codec
            .advance(
                &one_yes_or_no_question_request(),
                &(),
                &[DecisionRowReadoutVectors {
                    vectors: vec![vec![f64::NAN; 8], vec![0.0; 8], vec![1.0; 8]],
                }]
            ),
        Err(Decision2Error::QuestionScoresInvalid(
            QuestionScoresError::OptionScoreNotFinite {
                option_index: 0,
                ..
            }
        ))
    ));
}
