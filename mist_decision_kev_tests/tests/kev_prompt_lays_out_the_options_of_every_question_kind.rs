use std::iter;

use mist_decision::choice_option::ChoiceOption;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_kev_tests::tiny_kev_prompt::tiny_kev_prompt;
use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

#[test]
fn kev_prompt_lays_out_the_options_of_every_question_kind() {
    let tokenizer =
        ModelTokenizer::new(&TokenizerJson::read(&tiny_byte_level_tokenizer_path()).unwrap())
            .unwrap();
    let encode = |text: &str| tokenizer.encode(text).unwrap();
    let row = |parts: Vec<Vec<u32>>, suffix_token_offsets: Vec<usize>| DecisionRow {
        suffix_token_ids: parts.concat(),
        readout: DecisionRowReadout::FinalHiddenStates {
            suffix_token_offsets,
        },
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
            .render_decision_rows(&tokenizer, &request)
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
                vec![7, 13, 14],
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
                    vec![14, 19, 20],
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
                    vec![10, 16, 17],
                ),
            ],
        }
    );
}
