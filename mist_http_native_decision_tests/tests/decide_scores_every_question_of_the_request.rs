use serde_json::json;

use mist_decision_kev_tests::tiny_kev_decision_engine::tiny_kev_decision_engine;
use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;
use mist_http_native_decision_tests::tiny_kev_native_api_router::tiny_kev_native_api_router;
use mist_http_test_client::json_response::JsonResponse;

#[tokio::test]
async fn decide_scores_every_question_of_the_request() {
    let expected = tiny_kev_decision_engine()
        .unwrap()
        .decide(&DecisionRequest {
            state: "Shoes arrived late".to_owned(),
            questions: vec![
                DecisionQuestion {
                    name: "team".to_owned(),
                    instructions: "Which team?".to_owned(),
                    kind: DecisionQuestionKind::Choice {
                        options: vec![
                            ChoiceOption {
                                key: "billing".to_owned(),
                                description: None,
                            },
                            ChoiceOption {
                                key: "shipping".to_owned(),
                                description: Some("late parcels".to_owned()),
                            },
                        ],
                    },
                },
                DecisionQuestion {
                    name: "urgency".to_owned(),
                    instructions: "How urgent?".to_owned(),
                    kind: DecisionQuestionKind::Score {
                        levels: vec!["low".to_owned(), "high".to_owned()],
                    },
                },
                DecisionQuestion {
                    name: "angry".to_owned(),
                    instructions: "Angry?".to_owned(),
                    kind: DecisionQuestionKind::YesOrNo {
                        no_description: None,
                        yes_description: Some("shouting".to_owned()),
                    },
                },
            ],
        })
        .unwrap();
    let response = JsonResponse::post(
        tiny_kev_native_api_router().await.unwrap().router,
        "/v1/decide",
        &json!({
            "state": "Shoes arrived late",
            "questions": [
                {"name": "team", "instructions": "Which team?", "kind": {"choice": {"options": [
                    {"key": "billing", "description": "absent"},
                    {"key": "shipping", "description": {"text": "late parcels"}}
                ]}}},
                {"name": "urgency", "instructions": "How urgent?", "kind": {"score": {"levels": ["low", "high"]}}},
                {"name": "angry", "instructions": "Angry?", "kind": {"yes_or_no": {
                    "no_description": "absent",
                    "yes_description": {"text": "shouting"}
                }}}
            ]
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        [
            Some(json!(response.status.as_u16())),
            response.field("/question_scores")
        ],
        [Some(json!(200)), Some(json!(expected))]
    );
}
