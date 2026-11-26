use mist_admission_controller::admission_controller_error::AdmissionControllerError;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision_gateway::decision_gateway_error::DecisionGatewayError;
use mist_decision_gateway_tests::tiny_decision_gateway::TinyDecisionGateway;
use mist_decision_kev_tests::tiny_kev_decision_engine::tiny_kev_decision_engine;
use mist_engine_client::engine_client_error::EngineClientError;
use mist_inference_engine::inference_engine_error::InferenceEngineError;

#[tokio::test]
async fn decision_longer_than_one_sequence_is_rejected() {
    assert!(matches!(
        TinyDecisionGateway::start(tiny_kev_decision_engine().unwrap())
            .await
            .unwrap()
            .decision_gateway
            .decide(&DecisionRequest {
                state: "a".repeat(2_000),
                questions: vec![DecisionQuestion {
                    name: "angry".to_owned(),
                    instructions: "Angry?".to_owned(),
                    kind: DecisionQuestionKind::YesOrNo {
                        no_description: None,
                        yes_description: None,
                    },
                }],
            })
            .await,
        Err(DecisionGatewayError::SubmissionFailed(
            EngineClientError::SubmissionRejected(InferenceEngineError::SubmissionRejected(
                AdmissionControllerError::RequestCanNeverStart(_)
            ))
        ))
    ));
}
