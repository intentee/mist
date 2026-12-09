use mist_decision_clef_tests::tiny_clef_decision_engine::tiny_clef_decision_engine;
use mist_decision_request_fixtures::question_isolation_requests::QuestionIsolationRequests;

#[test]
fn clef_scores_a_question_jointly_with_the_other_questions() {
    let QuestionIsolationRequests {
        alone,
        asked_second,
    } = QuestionIsolationRequests::default();
    let mut tiny_clef = tiny_clef_decision_engine().unwrap();
    let alone_scores = tiny_clef.decide(&alone).unwrap();
    let asked_second_scores = tiny_clef.decide(&asked_second).unwrap();

    assert_ne!(
        asked_second_scores.get(1..).unwrap(),
        alone_scores.as_slice()
    );
}
