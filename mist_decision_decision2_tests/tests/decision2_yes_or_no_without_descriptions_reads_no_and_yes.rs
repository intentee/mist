use mist_decision_decision2_tests::tiny_decision2_prompt_encoder::tiny_decision2_prompt_encoder;
use mist_decision_decision2_tests::tiny_decision2_prompt_format::tiny_decision2_prompt_format;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;
use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;

fn rendered_yes_or_no(
    no_description: Option<String>,
    yes_description: Option<String>,
) -> DecisionRowsRequest {
    let prompt_encoder = tiny_decision2_prompt_encoder().unwrap();

    tiny_decision2_prompt_format()
        .render_decision_rows(
            &prompt_encoder,
            &mut MemoizingTokenizer::new(&prompt_encoder.tokenizer),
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
