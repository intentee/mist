use std::iter;

use mist_decision_kev_tests::tiny_kev_prompt::tiny_kev_prompt;
use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

#[test]
fn kev_prompt_lays_out_the_options_of_every_question_kind() {
    let tokenizer = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
        .unwrap()
        .model_tokenizer;
    let encode = |text: &str| tokenizer.encode(text).unwrap();
    let row = |parts: Vec<Vec<u32>>, row_token_offsets: Vec<usize>| DecisionRow {
        suffix_token_ids: parts.concat(),
        readout: DecisionRowReadout::FinalHiddenStates { row_token_offsets },
    };
    let request = DecisionRequest {
        state: "ticket".to_owned(),
        questions: vec![
            DecisionQuestion {
                name: "team".to_owned(),
                instructions: "Who?".to_owned(),
                kind: DecisionQuestionKind::Choice {
                    options: vec![
                        ChoiceOption {
                            key: "a".to_owned(),
                            description: None,
                        },
                        ChoiceOption {
                            key: "b".to_owned(),
                            description: Some("c".to_owned()),
                        },
                    ],
                },
            },
            DecisionQuestion {
                name: "angry".to_owned(),
                instructions: "Mad?".to_owned(),
                kind: DecisionQuestionKind::YesOrNo {
                    no_description: Some("calm".to_owned()),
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
        ],
    };

    assert_eq!(
        tiny_kev_prompt(&tokenizer)
            .unwrap()
            .render_decision_rows(&mut MemoizingTokenizer::new(&tokenizer), &request)
            .unwrap(),
        DecisionRowsRequest {
            shared_prefix_token_ids: iter::once(256).chain(encode("ticket")).collect(),
            first_row: row(
                vec![
                    vec![257],
                    encode("Who?"),
                    vec![258],
                    encode("a"),
                    vec![259, 258],
                    encode("b: c"),
                    vec![259, 260],
                ],
                vec![14, 20, 21],
            ),
            later_rows: vec![
                row(
                    vec![
                        vec![257],
                        encode("Mad?"),
                        vec![258],
                        encode("no: calm"),
                        vec![259, 258],
                        encode("yes"),
                        vec![259, 260],
                    ],
                    vec![21, 26, 27],
                ),
                row(
                    vec![
                        vec![257],
                        encode("When?"),
                        vec![258],
                        encode("low"),
                        vec![259, 258],
                        encode("high"),
                        vec![259, 260],
                    ],
                    vec![17, 23, 24],
                ),
            ],
        }
    );
}
