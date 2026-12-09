use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_decision_codec::tiny_kev_decision_codec;
use mist_decision_request_fixtures::one_yes_or_no_question_request::one_yes_or_no_question_request;

#[test]
fn answers_need_one_row_output_per_question() {
    assert!(matches!(
        tiny_kev_decision_codec()
            .unwrap()
            .advance(&one_yes_or_no_question_request(), &(), &[]),
        Err(KevError::RowOutputCountMismatch {
            row_output_count: 0,
            question_count: 1
        })
    ));
}
