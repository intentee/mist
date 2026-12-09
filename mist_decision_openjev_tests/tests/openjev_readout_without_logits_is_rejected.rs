use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_openjev::openjev_error::OpenJevError;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn openjev_readout_without_logits_is_rejected() {
    let decision_codec = tiny_openjev_decision_engine().unwrap().decision_codec;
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
    let RenderedRound { pending_round, .. } =
        decision_codec.render_decision_rows(&request).unwrap();

    assert!(matches!(
        decision_codec.advance(
            &request,
            &pending_round,
            &[DecisionRowReadoutVectors {
                vectors: Vec::new()
            }]
        ),
        Err(OpenJevError::LogitsVectorMissing {
            readout_vector_count: 0
        })
    ));
}
