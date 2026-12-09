use mist_decision_kev::kev_error::KevError;
use mist_decision_kev_tests::tiny_kev_decision_engine::tiny_kev_decision_engine;
use mist_decision_over_engine_client::decision_gateway_error::DecisionGatewayError;
use mist_decision_over_engine_client_tests::tiny_decision_gateway::TinyDecisionGateway;
use mist_decision_request::decision_request::DecisionRequest;
use mist_decision_request::decision_request_error::DecisionRequestError;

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
            KevError::DecisionRequestInvalid(DecisionRequestError::NoQuestions)
        ))
    ));
}
