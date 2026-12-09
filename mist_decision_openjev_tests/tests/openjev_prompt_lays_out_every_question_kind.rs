use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_row::DecisionRow;
use mist_tokenized_decision_request::decision_row_readout::DecisionRowReadout;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

fn chat_tokens(tokenizer: &ModelTokenizer, content: &str) -> Vec<u32> {
    let marker = |token: &str| tokenizer.token_id(token).unwrap();
    let text = |text: &str| tokenizer.encode(text).unwrap();

    [
        vec![marker("<|im_start|>")],
        text(&format!("user\n{content}")),
        vec![marker("<|im_end|>")],
        text("\n"),
        vec![marker("<|im_start|>")],
        text("assistant\n"),
        vec![marker("<think>")],
        text("\n\n"),
        vec![marker("</think>")],
        text("\n\n"),
    ]
    .concat()
}

fn whole_rows(
    DecisionRowsRequest {
        shared_prefix_token_ids,
        first_row,
        later_rows,
    }: DecisionRowsRequest,
) -> Vec<Vec<u32>> {
    let mut rows = vec![first_row];

    rows.extend(later_rows);
    rows.into_iter()
        .map(
            |DecisionRow {
                 suffix_token_ids,
                 readout,
             }| {
                assert_eq!(readout, DecisionRowReadout::LastTokenLogits);

                [shared_prefix_token_ids.clone(), suffix_token_ids].concat()
            },
        )
        .collect()
}

#[test]
fn openjev_prompt_lays_out_every_question_kind() {
    let tiny_openjev = tiny_openjev_decision_engine().unwrap();
    let tokenizer = &OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
        .unwrap()
        .model_tokenizer;

    assert_eq!(
        whole_rows(
            tiny_openjev
                .decision_codec
                .render_decision_rows(&DecisionRequest {
                        state: "late".to_owned(),
                        questions: vec![
                            DecisionQuestion {
                                name: "team".to_owned(),
                                instructions: "Who?".to_owned(),
                                kind: DecisionQuestionKind::Choice {
                                    options: vec![
                                        ChoiceOption {
                                            key: "billing".to_owned(),
                                            description: None,
                                        },
                                        ChoiceOption {
                                            key: "shipping".to_owned(),
                                            description: Some("parcels".to_owned()),
                                        },
                                    ],
                                },
                            },
                            DecisionQuestion {
                                name: "angry".to_owned(),
                                instructions: "Mad?".to_owned(),
                                kind: DecisionQuestionKind::YesOrNo {
                                    no_description: None,
                                    yes_description: Some(String::new()),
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
                .unwrap()
                .rows_request
        ),
        [
            "State:\nlate\n\nQuestion: Who?\nOptions:\n[A] billing: \n[B] shipping: parcels\n\nAnswer with the letter of the best option only.",
            "State:\nlate\n\nQuestion: Mad?\nOptions:\n[A] yes: The statement is true.\n[B] no: The statement is false.\n\nAnswer with the letter of the best option only.",
            "State:\nlate\n\nQuestion: When? Rate along the ordered levels below (lowest first).\nOptions:\n[A] 0: low\n[B] 1: high\n\nAnswer with the letter of the best option only.",
        ]
        .map(|content| chat_tokens(tokenizer, content))
    );
}
