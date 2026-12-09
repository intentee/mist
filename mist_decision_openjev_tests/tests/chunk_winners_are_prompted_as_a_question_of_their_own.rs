use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::decision_progress::DecisionProgress;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_openjev_tests::more_choice_options_than_letters::more_choice_options_than_letters;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn chunk_winners_are_prompted_as_a_question_of_their_own() {
    let decision_codec = tiny_openjev_decision_engine().unwrap().decision_codec;
    let options = more_choice_options_than_letters();
    let request_of = |options: Vec<ChoiceOption>| DecisionRequest {
        state: "s".to_owned(),
        questions: vec![DecisionQuestion {
            name: "team".to_owned(),
            instructions: "Who?".to_owned(),
            kind: DecisionQuestionKind::Choice { options },
        }],
    };
    let request = request_of(options.clone());
    let RenderedRound { pending_round, .. } =
        decision_codec.render_decision_rows(&request).unwrap();
    let logits_favouring = |favoured_token_id: u32| DecisionRowReadoutVectors {
        vectors: vec![
            (0..272)
                .map(|token_id| {
                    if token_id == favoured_token_id {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
        ],
    };
    let RenderedRound {
        rows_request: winners_rows_request,
        ..
    } = decision_codec
        .render_decision_rows(&request_of(vec![
            options.get(1).unwrap().clone(),
            options.get(29).unwrap().clone(),
        ]))
        .unwrap();

    assert!(matches!(
        decision_codec
            .advance(&request, &pending_round, &[logits_favouring(66), logits_favouring(67)])
            .unwrap(),
        DecisionProgress::Continued {
            next_round: RenderedRound { rows_request, .. }
        } if rows_request == winners_rows_request
    ));
}
