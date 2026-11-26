use mist_decision::choice_option::ChoiceOption;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_decision2::decision2_prompt_encoder::Decision2PromptEncoder;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;
use mist_decision_rows::decision_row::DecisionRow;
use mist_decision_rows::decision_row_readout::DecisionRowReadout;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

const SUFFIX: &str =
    "\n\nSelect the single option best supported by the context and instructions.\nDecision:";

#[test]
fn decision2_prompt_lays_out_every_question_kind() {
    let tokenizer =
        ModelTokenizer::new(&TokenizerDocument::read(&tiny_byte_level_tokenizer_path()).unwrap())
            .unwrap();
    let encode = |text: &str| tokenizer.encode(text).unwrap();
    let shared_prefix = encode("Context:\nlate\n\nTask type: ");
    let row = |task_type: &str, instructions: &str, options: &[&str]| {
        let mut token_ids = encode(&format!(
            "Context:\nlate\n\nTask type: {task_type}\nQuestion:\n{instructions}\nOptions:"
        ));
        let mut readout_offsets = Vec::new();

        for option in options.iter().copied().chain([SUFFIX]) {
            token_ids.extend(encode(option));
            readout_offsets.push(token_ids.len() - 1 - shared_prefix.len());
        }

        DecisionRow {
            suffix_token_ids: token_ids.split_off(shared_prefix.len()),
            readout: DecisionRowReadout::FinalHiddenStates {
                suffix_token_offsets: readout_offsets,
            },
        }
    };

    assert_eq!(
        tiny_decision2_prompt_format()
            .render_decision_rows(
                &Decision2PromptEncoder::new(tokenizer.clone()).unwrap(),
                &DecisionRequest {
                    state: "late".to_owned(),
                    questions: vec![
                        DecisionQuestion {
                            name: "team".to_owned(),
                            instructions: "Who?".to_owned(),
                            kind: DecisionQuestionKind::Choice {
                                options: vec![
                                    ChoiceOption {
                                        key: "a\"b".to_owned(),
                                        description: None,
                                    },
                                    ChoiceOption {
                                        key: "c".to_owned(),
                                        description: Some("d".to_owned()),
                                    },
                                ],
                            },
                        },
                        DecisionQuestion {
                            name: "angry".to_owned(),
                            instructions: "Mad?".to_owned(),
                            kind: DecisionQuestionKind::YesOrNo {
                                no_description: None,
                                yes_description: Some("loud".to_owned()),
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
                },
            )
            .unwrap(),
        DecisionRowsRequest {
            shared_prefix_token_ids: shared_prefix.clone(),
            first_row: row(
                "choice",
                "Who?",
                &[
                    "\n<option>\n{\"description\":null,\"key\":\"a\\\"b\"}\n</option>",
                    "\n<option>\n{\"description\":\"d\",\"key\":\"c\"}\n</option>",
                ]
            ),
            later_rows: vec![
                row(
                    "noul",
                    "Mad?",
                    &[
                        "\n<option>\n{\"description\":\"No\",\"key\":\"false\"}\n</option>",
                        "\n<option>\n{\"description\":\"loud\",\"key\":\"true\"}\n</option>",
                    ]
                ),
                row(
                    "score",
                    "When?",
                    &[
                        "\n<option>\n{\"description\":\"low\",\"key\":\"0\"}\n</option>",
                        "\n<option>\n{\"description\":\"high\",\"key\":\"1\"}\n</option>",
                    ]
                ),
            ],
        }
    );
}
