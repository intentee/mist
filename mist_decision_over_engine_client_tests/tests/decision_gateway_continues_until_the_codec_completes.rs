use mist_decision_openjev_tests::more_choice_options_than_letters::more_choice_options_than_letters;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_over_engine_client_tests::tiny_decision_gateway::TinyDecisionGateway;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;

#[tokio::test]
async fn decision_gateway_continues_until_the_codec_completes() {
    let request = DecisionRequest {
        state: "Two charges on my card!".to_owned(),
        questions: vec![DecisionQuestion {
            name: "team".to_owned(),
            instructions: "Which team?".to_owned(),
            kind: DecisionQuestionKind::Choice {
                options: more_choice_options_than_letters(),
            },
        }],
    };
    let expected = tiny_openjev_decision_engine()
        .unwrap()
        .decide(&request)
        .unwrap();

    assert_eq!(
        TinyDecisionGateway::start(tiny_openjev_decision_engine().unwrap())
            .await
            .unwrap()
            .decision_gateway
            .decide(&request)
            .await
            .unwrap(),
        expected
    );
}
