use mist_decision_family_codec_trait::question_scores::QuestionScores;
use mist_decision_kev_tests::tiny_kev_decision_engine::tiny_kev_decision_engine;
use mist_decision_request_fixtures::question_isolation_requests::QuestionIsolationRequests;

#[test]
fn question_answer_does_not_depend_on_the_other_questions() {
    let QuestionIsolationRequests {
        alone,
        asked_second,
    } = QuestionIsolationRequests::default();
    let mut tiny_kev = tiny_kev_decision_engine().unwrap();
    let alone_scores = tiny_kev.decide(&alone).unwrap();
    let asked_second_scores = tiny_kev.decide(&asked_second).unwrap();

    assert_eq!(
        asked_second_scores.get(1..).unwrap(),
        alone_scores.as_slice(),
        "{:?}",
        asked_second_scores
            .iter()
            .map(|QuestionScores { option_scores, .. }| option_scores.len())
            .collect::<Vec<usize>>()
    );
}
