use mist_decision_decision2_tests::tiny_decision2_engine::tiny_decision2_engine;
use mist_decision_request_fixtures::question_isolation_requests::QuestionIsolationRequests;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;

#[test]
fn decision2_question_answer_on_a_qwen3_backbone_does_not_depend_on_the_other_questions() {
    let QuestionIsolationRequests {
        alone,
        asked_second,
    } = QuestionIsolationRequests::default();
    let mut tiny_decision2 =
        tiny_decision2_engine(TinyEngineThreadParts::load_byte_level_qwen3()).unwrap();
    let alone_scores = tiny_decision2.decide(&alone).unwrap();
    let asked_second_scores = tiny_decision2.decide(&asked_second).unwrap();

    assert_eq!(
        asked_second_scores.get(1..).unwrap(),
        alone_scores.as_slice()
    );
}
