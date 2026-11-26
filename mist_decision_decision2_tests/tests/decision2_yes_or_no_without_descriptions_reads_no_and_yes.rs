use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

fn rendered_yes_or_no(
    no_description: Option<String>,
    yes_description: Option<String>,
) -> DecisionRowsRequest {
    tiny_decision2_prompt_format()
        .render_decision_rows(
            &ModelTokenizer::new(
                &TokenizerDocument::read(&tiny_byte_level_tokenizer_path()).unwrap(),
            )
            .unwrap(),
            &DecisionRequest {
                state: "s".to_owned(),
                questions: vec![DecisionQuestion {
                    name: "angry".to_owned(),
                    instructions: "Mad?".to_owned(),
                    kind: DecisionQuestionKind::YesOrNo {
                        no_description,
                        yes_description,
                    },
                }],
            },
        )
        .unwrap()
}

#[test]
fn decision2_yes_or_no_without_descriptions_reads_no_and_yes() {
    assert_eq!(
        rendered_yes_or_no(None, None),
        rendered_yes_or_no(Some("No".to_owned()), Some("Yes".to_owned()))
    );
}
