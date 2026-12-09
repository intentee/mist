use crate::kev_suite_record::KevSuiteRecord;
use crate::kev_suite_records_error::KevSuiteRecordsError;
use crate::kev_suite_request::KevSuiteRequest;
use crate::labelled_decision_request::LabelledDecisionRequest;

/// # Errors
///
/// Returns the [`KevSuiteRecordsError`] of a line that is not a Kev-suite record, or of a record labelled outside its options.
pub fn expressible_labelled_requests(
    jsonl: &str,
) -> Result<Vec<LabelledDecisionRequest>, KevSuiteRecordsError> {
    jsonl
        .lines()
        .zip(1_usize..)
        .filter_map(|(line, line_number)| {
            serde_json::from_str::<KevSuiteRecord>(line)
                .map_err(|source| KevSuiteRecordsError::RecordNotParsed {
                    line_number,
                    source,
                })
                .and_then(KevSuiteRecord::request)
                .map(|request| match request {
                    KevSuiteRequest::Expressible(labelled_request) => Some(labelled_request),
                    KevSuiteRequest::HoldsNonText => None,
                })
                .transpose()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use mist_decision_request::choice_option::ChoiceOption;
    use mist_decision_request::decision_question::DecisionQuestion;
    use mist_decision_request::decision_question_kind::DecisionQuestionKind;
    use mist_decision_request::decision_request::DecisionRequest;

    use super::expressible_labelled_requests;
    use crate::kev_suite_records_error::KevSuiteRecordsError;
    use crate::labelled_decision_request::LabelledDecisionRequest;

    fn single_question(record_question: &str) -> String {
        format!(
            r#"{{"state": "s", "questions": {{"q": {record_question}}}, "_meta": {{"row": 1}}}}"#
        )
    }

    fn only_question_kind(jsonl: &str) -> DecisionQuestionKind {
        let mut records = expressible_labelled_requests(jsonl).unwrap();

        records.pop().unwrap().request.questions.pop().unwrap().kind
    }

    #[test]
    fn choice_record_becomes_a_request_with_its_options_in_file_order() {
        assert_eq!(
            expressible_labelled_requests(&single_question(
                r#"{"type": "choice", "instructions": "Which?", "criteria": {"zeta": "last letter", "alpha": null}, "label": "alpha", "src": "x"}"#
            ))
            .unwrap(),
            [LabelledDecisionRequest {
                request: DecisionRequest {
                    state: "s".to_owned(),
                    questions: vec![DecisionQuestion {
                        name: "q".to_owned(),
                        instructions: "Which?".to_owned(),
                        kind: DecisionQuestionKind::Choice {
                            options: vec![
                                ChoiceOption {
                                    key: "zeta".to_owned(),
                                    description: Some("last letter".to_owned()),
                                },
                                ChoiceOption {
                                    key: "alpha".to_owned(),
                                    description: None,
                                },
                            ],
                        },
                    }],
                },
                expected_option_index_of_each_question: vec![1],
            }]
        );
    }

    #[test]
    fn yes_or_no_criteria_describe_the_yes_and_no_options() {
        assert_eq!(
            only_question_kind(&single_question(
                r#"{"type": "noul", "instructions": "Yes?", "criteria": {"true": "Clearly", "false": null}, "label": true, "src": "x"}"#
            )),
            DecisionQuestionKind::YesOrNo {
                no_description: None,
                yes_description: Some("Clearly".to_owned()),
            }
        );
    }

    #[test]
    fn yes_or_no_question_without_criteria_has_no_option_descriptions() {
        assert_eq!(
            only_question_kind(&single_question(
                r#"{"type": "noul", "instructions": "Yes?", "label": false, "src": "x"}"#
            )),
            DecisionQuestionKind::YesOrNo {
                no_description: None,
                yes_description: None,
            }
        );
    }

    #[test]
    fn yes_and_no_answers_expect_the_yes_and_the_no_option() {
        assert_eq!(
            expressible_labelled_requests(
                r#"{"state": "s", "questions": {"q": {"type": "noul", "instructions": "Yes?", "label": true, "src": "x"}, "r": {"type": "noul", "instructions": "No?", "label": false, "src": "x"}}, "_meta": {"row": 1}}"#
            )
            .unwrap()
            .pop()
            .unwrap()
            .expected_option_index_of_each_question,
            [1, 0]
        );
    }

    #[test]
    fn score_record_keeps_its_levels_and_label() {
        assert_eq!(
            expressible_labelled_requests(&single_question(
                r#"{"type": "score", "instructions": "How?", "criteria": ["low", "high"], "label": 1, "src": "x"}"#
            ))
            .unwrap()
            .pop()
            .unwrap()
            .expected_option_index_of_each_question,
            [1]
        );
    }

    #[test]
    fn records_with_structured_content_are_left_out() {
        let structured_state = r#"{"state": [{"role": "customer"}], "questions": {}, "_meta": {}}"#;
        let structured_instructions = single_question(
            r#"{"type": "noul", "instructions": {"question": "Yes?", "focus": "All."}, "label": true, "src": "x"}"#,
        );

        assert_eq!(
            expressible_labelled_requests(&format!(
                "{structured_state}\n{structured_instructions}\n"
            ))
            .unwrap(),
            []
        );
    }

    #[test]
    fn choice_label_that_is_no_option_is_rejected() {
        assert!(matches!(
            expressible_labelled_requests(&single_question(
                r#"{"type": "choice", "instructions": "Which?", "criteria": {"a": null}, "label": "b", "src": "x"}"#
            )),
            Err(KevSuiteRecordsError::ChoiceLabelNotAnOption { question_name, label })
                if question_name == "q" && label == "b"
        ));
    }

    #[test]
    fn score_label_past_the_levels_is_rejected() {
        assert!(matches!(
            expressible_labelled_requests(&single_question(
                r#"{"type": "score", "instructions": "How?", "criteria": ["low"], "label": 1, "src": "x"}"#
            )),
            Err(KevSuiteRecordsError::ScoreLabelPastTheLevels {
                level_index: 1,
                level_count: 1,
                ..
            })
        ));
    }

    #[test]
    fn state_that_is_neither_text_nor_structured_is_rejected() {
        assert!(matches!(
            expressible_labelled_requests(
                "{\"state\": \"s\", \"questions\": {}, \"_meta\": {}}\n{\"state\": 5, \"questions\": {}, \"_meta\": {}}"
            ),
            Err(KevSuiteRecordsError::RecordNotParsed { line_number: 2, .. })
        ));
    }

    #[test]
    fn choice_criteria_that_are_not_an_object_are_rejected() {
        assert!(matches!(
            expressible_labelled_requests(&single_question(
                r#"{"type": "choice", "instructions": "Which?", "criteria": ["a"], "label": "a", "src": "x"}"#
            )),
            Err(KevSuiteRecordsError::RecordNotParsed { line_number: 1, .. })
        ));
    }

    #[test]
    fn record_with_an_unknown_field_is_rejected() {
        assert!(matches!(
            expressible_labelled_requests(
                r#"{"state": "s", "questions": {}, "_meta": {}, "extra": 1}"#
            ),
            Err(KevSuiteRecordsError::RecordNotParsed { line_number: 1, .. })
        ));
    }
}
