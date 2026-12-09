use std::collections::BTreeMap;

use mist_decision_decision2::decision2_decision_codec::Decision2DecisionCodec;
use mist_decision_decision2::decision2_score_bias::Decision2ScoreBias;
use mist_decision_decision2_tests::explicit_decision2_head::explicit_decision2_head;
use mist_decision_decision2_tests::tiny_decision2_prompt_encoder::tiny_decision2_prompt_encoder;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;
use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_family_codec_trait::decision_progress::DecisionProgress;
use mist_decision_family_codec_trait::question_scores::QuestionScores;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;

#[test]
fn score_bias_leaves_score_questions_of_other_level_counts_unchanged() {
    assert_eq!(
        Decision2DecisionCodec {
            prompt_format: tiny_decision2_prompt_format(),
            head: explicit_decision2_head().unwrap(),
            score_bias: Decision2ScoreBias {
                level_offsets: BTreeMap::from([(3, vec![0.5, -0.5, 0.25])]),
            },
            readout_temperature: 1.0,
            prompt_encoder: tiny_decision2_prompt_encoder().unwrap(),
        }
        .advance(
            &DecisionRequest {
                state: "s".to_owned(),
                questions: vec![DecisionQuestion {
                    name: "urgency".to_owned(),
                    instructions: "How urgent?".to_owned(),
                    kind: DecisionQuestionKind::Score {
                        levels: vec!["low".to_owned(), "high".to_owned()],
                    },
                }],
            },
            &(),
            &[DecisionRowReadoutVectors {
                vectors: vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.0, 1.0]],
            }]
        )
        .unwrap(),
        DecisionProgress::Completed {
            question_scores: vec![
                QuestionScores::from_scores("urgency".to_owned(), &[4.0, 1.0]).unwrap()
            ]
        }
    );
}
