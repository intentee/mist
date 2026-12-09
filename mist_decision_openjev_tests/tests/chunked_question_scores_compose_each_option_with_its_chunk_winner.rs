use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::decision_progress::DecisionProgress;
use mist_decision_family_codec_trait::question_scores::QuestionScores;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_openjev_tests::more_choice_options_than_letters::more_choice_options_than_letters;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn chunked_question_scores_compose_each_option_with_its_chunk_winner() {
    let decision_codec = tiny_openjev_decision_engine().unwrap().decision_codec;
    let request = DecisionRequest {
        state: "s".to_owned(),
        questions: vec![DecisionQuestion {
            name: "team".to_owned(),
            instructions: "Who?".to_owned(),
            kind: DecisionQuestionKind::Choice {
                options: more_choice_options_than_letters(),
            },
        }],
    };
    let label_logits =
        |first_label_logit: f64, second_label_logit: f64| DecisionRowReadoutVectors {
            vectors: vec![
                (0..272)
                    .map(|token_id| match token_id {
                        65 => first_label_logit,
                        66 => second_label_logit,
                        _ => 0.0,
                    })
                    .collect(),
            ],
        };
    let RenderedRound { pending_round, .. } =
        decision_codec.render_decision_rows(&request).unwrap();
    let first_chunk_winner = 0.85 / 0.85;
    let second_chunk_winner = 2.55 / 0.85;
    let scores: Vec<f64> = (0..53)
        .map(|option_index| match option_index {
            0 => first_chunk_winner + (-0.5 / 0.85 - 3.4 / 0.85),
            1 => first_chunk_winner + (3.4 / 0.85 - 3.4 / 0.85),
            2..27 => first_chunk_winner + (0.0 - 3.4 / 0.85),
            27 => second_chunk_winner + (1.7 / 0.85 - 1.7 / 0.85),
            _ => second_chunk_winner + (0.0 - 1.7 / 0.85),
        })
        .collect();

    assert_eq!(
        match decision_codec
            .advance(
                &request,
                &pending_round,
                &[label_logits(-0.5, 3.4), label_logits(1.7, 0.0)],
            )
            .unwrap()
        {
            DecisionProgress::Continued {
                next_round:
                    RenderedRound {
                        pending_round: winners_pending_round,
                        ..
                    },
            } => decision_codec
                .advance(
                    &request,
                    &winners_pending_round,
                    &[label_logits(0.85, 2.55)]
                )
                .unwrap(),
            completed @ DecisionProgress::Completed { .. } => completed,
        },
        DecisionProgress::Completed {
            question_scores: vec![QuestionScores::from_scores("team".to_owned(), &scores).unwrap()]
        }
    );
}
