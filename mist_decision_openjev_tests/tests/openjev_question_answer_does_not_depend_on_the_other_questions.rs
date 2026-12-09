use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_request_fixtures::question_isolation_requests::QuestionIsolationRequests;

#[test]
fn openjev_question_answer_does_not_depend_on_the_other_questions() {
    let QuestionIsolationRequests {
        alone,
        asked_second,
    } = QuestionIsolationRequests::default();
    let mut tiny_openjev = tiny_openjev_decision_engine().unwrap();
    let alone_scores = tiny_openjev.decide(&alone).unwrap();
    let asked_second_scores = tiny_openjev.decide(&asked_second).unwrap();

    assert_eq!(
        asked_second_scores.get(1..).unwrap(),
        alone_scores.as_slice()
    );
}
