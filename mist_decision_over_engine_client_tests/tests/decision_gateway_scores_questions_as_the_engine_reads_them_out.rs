use mist_decision_kev_tests::tiny_kev_decision_engine::tiny_kev_decision_engine;
use mist_decision_over_engine_client_tests::tiny_decision_gateway::TinyDecisionGateway;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;

#[tokio::test]
async fn decision_gateway_scores_questions_as_the_engine_reads_them_out() {
    let request = DecisionRequest {
        state: "Two charges on my card!".to_owned(),
        questions: vec![
            DecisionQuestion {
                name: "angry".to_owned(),
                instructions: "Is the customer angry?".to_owned(),
                kind: DecisionQuestionKind::YesOrNo {
                    no_description: None,
                    yes_description: None,
                },
            },
            DecisionQuestion {
                name: "urgency".to_owned(),
                instructions: "How urgent?".to_owned(),
                kind: DecisionQuestionKind::Score {
                    levels: vec!["low".to_owned(), "high".to_owned()],
                },
            },
        ],
    };
    let expected = tiny_kev_decision_engine()
        .unwrap()
        .decide(&request)
        .unwrap();

    assert_eq!(
        TinyDecisionGateway::start(tiny_kev_decision_engine().unwrap())
            .await
            .unwrap()
            .decision_gateway
            .decide(&request)
            .await
            .unwrap(),
        expected
    );
}
