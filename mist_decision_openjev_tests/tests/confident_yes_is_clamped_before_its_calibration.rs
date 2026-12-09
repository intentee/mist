use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::decision_progress::DecisionProgress;
use mist_decision_family_codec_trait::question_scores::QuestionScores;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn confident_yes_is_clamped_before_its_calibration() {
    let logits: Vec<f64> = (0..272)
        .map(|token_id| match token_id {
            65 => 100.0,
            _ => 0.0,
        })
        .collect();

    let decision_codec = tiny_openjev_decision_engine().unwrap().decision_codec;
    let request = DecisionRequest {
        state: "s".to_owned(),
        questions: vec![DecisionQuestion {
            name: "q".to_owned(),
            instructions: "Which?".to_owned(),
            kind: DecisionQuestionKind::YesOrNo {
                no_description: None,
                yes_description: None,
            },
        }],
    };
    let RenderedRound { pending_round, .. } =
        decision_codec.render_decision_rows(&request).unwrap();

    assert_eq!(
        decision_codec
            .advance(
                &request,
                &pending_round,
                &[DecisionRowReadoutVectors {
                    vectors: vec![logits]
                }]
            )
            .unwrap(),
        DecisionProgress::Completed {
            question_scores: vec![{
                let clamped_yes_probability: f64 = 1.0 - 1e-4;

                QuestionScores::from_scores(
                    "q".to_owned(),
                    &[
                        0.0,
                        (clamped_yes_probability / (1.0 - clamped_yes_probability)).ln()
                            / 1.829_074,
                    ],
                )
                .unwrap()
            }]
        }
    );
}
