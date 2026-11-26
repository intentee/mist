use mist_decision::choice_option::ChoiceOption;
use mist_decision::decision_question::DecisionQuestion;
use mist_decision::decision_question_kind::DecisionQuestionKind;
use mist_decision::decision_request::DecisionRequest;
use mist_decision::question_scores::QuestionScores;
use mist_decision_clef_tests::tiny_clef_decision_engine::tiny_clef_decision_engine;

#[test]
fn choice_option_order_in_the_request_does_not_change_the_scores() {
    let mut tiny_clef = tiny_clef_decision_engine().unwrap();
    let request = |question: DecisionQuestion| DecisionRequest {
        state: "Two charges on my card!".to_owned(),
        questions: vec![question],
    };
    let in_order = tiny_clef
        .decide(&request(DecisionQuestion {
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
                        description: None,
                    },
                ],
            },
        }))
        .unwrap();
    let reversed = tiny_clef
        .decide(&request(DecisionQuestion {
            name: "team".to_owned(),
            instructions: "Which team?".to_owned(),
            kind: DecisionQuestionKind::Choice {
                options: vec![
                    ChoiceOption {
                        key: "shipping".to_owned(),
                        description: None,
                    },
                    ChoiceOption {
                        key: "billing".to_owned(),
                        description: None,
                    },
                ],
            },
        }))
        .unwrap();

    assert_eq!(
        in_order,
        reversed
            .into_iter()
            .map(
                |QuestionScores {
                     question_name,
                     mut option_scores,
                 }| {
                    option_scores.reverse();

                    QuestionScores {
                        question_name,
                        option_scores,
                    }
                }
            )
            .collect::<Vec<QuestionScores>>()
    );
}
