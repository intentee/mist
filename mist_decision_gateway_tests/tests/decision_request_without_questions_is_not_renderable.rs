use mist_decision::decision_error::DecisionError;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_gateway::decision_gateway_error::DecisionGatewayError;
use mist_decision_gateway_tests::tiny_decision_gateway::TinyDecisionGateway;
use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_decision_engine::tiny_kev_decision_engine;

#[tokio::test]
async fn decision_request_without_questions_is_not_renderable() {
    assert!(matches!(
        TinyDecisionGateway::start(tiny_kev_decision_engine().unwrap())
            .await
            .unwrap()
            .decision_gateway
            .decide(&DecisionRequest {
                state: "s".to_owned(),
                questions: Vec::new(),
            })
            .await,
        Err(DecisionGatewayError::DecisionNotRenderable(
            KevError::DecisionRequestInvalid(DecisionError::NoQuestions)
        ))
    ));
}
