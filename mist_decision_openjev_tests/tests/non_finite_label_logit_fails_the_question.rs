use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::question_scores_error::QuestionScoresError;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_openjev::openjev_error::OpenJevError;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn non_finite_label_logit_fails_the_question() {
    let logits: Vec<f64> = (0..272)
        .map(|token_id| match token_id {
            66 => f64::NAN,
            _ => 0.0,
        })
        .collect();

    let decision_codec = tiny_openjev_decision_engine().unwrap().decision_codec;
    let request = DecisionRequest {
        state: "s".to_owned(),
        questions: vec![DecisionQuestion {
            name: "q".to_owned(),
            instructions: "When?".to_owned(),
            kind: DecisionQuestionKind::Score {
                levels: vec!["low".to_owned(), "high".to_owned()],
            },
        }],
    };
    let RenderedRound { pending_round, .. } =
        decision_codec.render_decision_rows(&request).unwrap();

    assert!(matches!(
        decision_codec.advance(
            &request,
            &pending_round,
            &[DecisionRowReadoutVectors {
                vectors: vec![logits]
            }]
        ),
        Err(OpenJevError::QuestionScoresInvalid(
            QuestionScoresError::OptionScoreNotFinite {
                option_index: 1,
                ..
            }
        ))
    ));
}
