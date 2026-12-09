use mist_decision_clef::clef_error::ClefError;
use mist_decision_clef_tests::tiny_clef::TinyClef;
use mist_decision_clef_tests::tiny_clef_decision_engine::tiny_clef_decision_engine;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn hidden_states_shorter_than_the_prompt_are_rejected() {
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
                vectors: vec![
                    vec![
                        0.0;
                        TinyClef::default()
                            .head_layout
                            .readout_program()
                            .unwrap()
                            .returned_width()
                            .get()
                            .try_into()
                            .unwrap()
                    ];
                    3
                ]
            }]
        ),
        Err(ClefError::SpanOutsideHiddenStates {
            hidden_state_count: 3,
            ..
        })
    ));
}
