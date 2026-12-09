use mist_decision_clef::clef_question_spans::ClefQuestionSpans;
use mist_decision_clef::token_span::TokenSpan;
use mist_decision_clef_tests::prior_only_clef::PriorOnlyClef;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::decision_progress::DecisionProgress;
use mist_decision_family_codec_trait::question_scores::QuestionScores;
use mist_decision_family_codec_trait::rendered_round::RenderedRound;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_f64_vector_math::dot_product::dot_product;
use mist_f64_vector_math::elementwise_sum::elementwise_sum;
use mist_f64_vector_math::l2_normalized::l2_normalized;
use mist_f64_vector_math::layer_norm::LayerNorm;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

fn mean_of_copies(vector: &[f64], count: usize) -> Vec<f64> {
    (1..count)
        .fold(vector.to_vec(), |sum, _| elementwise_sum(&sum, vector))
        .iter()
        .map(|sum| sum / f64::from(u32::try_from(count).unwrap()))
        .collect()
}

#[test]
fn clef_prior_scores_options_by_their_lexical_similarity_to_the_question() {
    let PriorOnlyClef {
        decision_codec: codec,
        readout_program,
    } = PriorOnlyClef::write().unwrap();
    let request = DecisionRequest {
        state: "s".to_owned(),
        questions: vec![
            DecisionQuestion {
                name: "angry".to_owned(),
                instructions: "Mad?".to_owned(),
                kind: DecisionQuestionKind::YesOrNo {
                    no_description: None,
                    yes_description: None,
                },
            },
            DecisionQuestion {
                name: "urgency".to_owned(),
                instructions: "When?".to_owned(),
                kind: DecisionQuestionKind::Score {
                    levels: vec!["low".to_owned(), "high".to_owned()],
                },
            },
            DecisionQuestion {
                name: "impact".to_owned(),
                instructions: "Cost?".to_owned(),
                kind: DecisionQuestionKind::Score {
                    levels: vec!["low".to_owned(), "high".to_owned()],
                },
            },
        ],
    };
    let RenderedRound { pending_round, .. } = codec.render_decision_rows(&request).unwrap();
    let hidden_state = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let normalized = LayerNorm {
        weight: vec![1.0; 8],
        bias: vec![0.0; 8],
        epsilon: 1e-5,
        width: 8.0,
    }
    .normalize(&hidden_state);
    let prior = |anchor: &[f64], &TokenSpan { start, end }: &TokenSpan| {
        let span_token_ids = pending_round.token_ids.get(start..end).unwrap();
        let token_count = f64::from(u32::try_from(span_token_ids.len()).unwrap());
        let even_token_count = span_token_ids
            .iter()
            .filter(|token_id| token_id.is_multiple_of(2))
            .count();
        let even_share = f64::from(u32::try_from(even_token_count).unwrap()) / token_count;
        let odd_share = f64::from(u32::try_from(span_token_ids.len() - even_token_count).unwrap())
            / token_count;

        dot_product(
            &l2_normalized(&[even_share, odd_share, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            anchor,
        )
    };
    let option_priors = |ClefQuestionSpans {
                             question_span,
                             option_spans,
                             ..
                         }: &ClefQuestionSpans| {
        let anchor = l2_normalized(&elementwise_sum(
            &mean_of_copies(&normalized, question_span.end - question_span.start),
            &normalized,
        ));

        option_spans
            .iter()
            .map(|option_span| prior(&anchor, option_span))
            .collect::<Vec<f64>>()
    };
    let yes_or_no_priors = option_priors(pending_round.questions.first().unwrap());
    let score_priors = option_priors(pending_round.questions.get(1).unwrap());
    let repeated_score_priors = option_priors(pending_round.questions.get(2).unwrap());

    assert_eq!(
        codec
            .advance(
                &request,
                &pending_round,
                &[DecisionRowReadoutVectors {
                    vectors: vec![
                        readout_program.execute(&hidden_state).unwrap();
                        pending_round.token_ids.len()
                    ],
                }]
            )
            .unwrap(),
        DecisionProgress::Completed {
            question_scores: vec![
                QuestionScores::from_scores(
                    "angry".to_owned(),
                    &[
                        *yes_or_no_priors.get(1).unwrap(),
                        *yes_or_no_priors.first().unwrap()
                    ]
                )
                .unwrap(),
                QuestionScores::from_scores("urgency".to_owned(), &score_priors).unwrap(),
                QuestionScores::from_scores("impact".to_owned(), &repeated_score_priors).unwrap(),
            ]
        }
    );
}
