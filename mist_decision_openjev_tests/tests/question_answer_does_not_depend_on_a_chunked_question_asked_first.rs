use mist_decision_openjev_tests::more_choice_options_than_letters::more_choice_options_than_letters;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_decision_request_fixtures::question_isolation_requests::QuestionIsolationRequests;

#[test]
fn question_answer_does_not_depend_on_a_chunked_question_asked_first() {
    let QuestionIsolationRequests { alone, .. } = QuestionIsolationRequests::default();
    let mut tiny_openjev = tiny_openjev_decision_engine().unwrap();
    let alone_scores = tiny_openjev.decide(&alone).unwrap();
    let after_chunked_question_scores = tiny_openjev
        .decide(&DecisionRequest {
            state: alone.state.clone(),
            questions: [
                vec![DecisionQuestion {
                    name: "team".to_owned(),
                    instructions: "Who?".to_owned(),
                    kind: DecisionQuestionKind::Choice {
                        options: more_choice_options_than_letters(),
                    },
                }],
                alone.questions,
            ]
            .concat(),
        })
        .unwrap();

    assert_eq!(
        after_chunked_question_scores.get(1..).unwrap(),
        alone_scores.as_slice()
    );
}
