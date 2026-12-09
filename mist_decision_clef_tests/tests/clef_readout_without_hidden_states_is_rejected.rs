use mist_decision_clef::clef_error::ClefError;
use mist_decision_clef_tests::tiny_clef_decision_engine::tiny_clef_decision_engine;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn clef_readout_without_hidden_states_is_rejected() {
    let tiny_clef = tiny_clef_decision_engine().unwrap();
    let request = DecisionRequest {
        state: "s".to_owned(),
        questions: vec![DecisionQuestion {
            name: "angry".to_owned(),
            instructions: "Mad?".to_owned(),
            kind: DecisionQuestionKind::YesOrNo {
                no_description: None,
                yes_description: None,
            },
        }],
    };
    let RenderedRound { pending_round, .. } = tiny_clef
        .decision_codec
        .render_decision_rows(&request)
        .unwrap();

    assert!(matches!(
        tiny_clef.decision_codec.advance(
            &request,
            &pending_round,
            &[DecisionRowReadoutVectors {
                vectors: Vec::new()
            }]
        ),
        Err(ClefError::HiddenStatesMissing)
    ));
}
