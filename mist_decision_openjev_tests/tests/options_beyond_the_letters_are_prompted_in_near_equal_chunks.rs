use mist_decision_family_codec_trait::decision_codec::DecisionCodec;
use mist_decision_openjev_tests::more_choice_options_than_letters::more_choice_options_than_letters;
use mist_decision_openjev_tests::tiny_openjev_decision_engine::tiny_openjev_decision_engine;
use mist_decision_request::choice_option::ChoiceOption;
use mist_decision_request::decision_question::DecisionQuestion;
use mist_decision_request::decision_question_kind::DecisionQuestionKind;
use mist_decision_request::decision_request::DecisionRequest;

#[test]
fn options_beyond_the_letters_are_prompted_in_near_equal_chunks() {
    let decision_codec = tiny_openjev_decision_engine().unwrap().decision_codec;
    let options = more_choice_options_than_letters();
    let choice_question = |name: &str, options: &[ChoiceOption]| DecisionQuestion {
        name: name.to_owned(),
        instructions: "Who?".to_owned(),
        kind: DecisionQuestionKind::Choice {
            options: options.to_vec(),
        },
    };
    let rows_request = |questions: Vec<DecisionQuestion>| {
        decision_codec
            .render_decision_rows(&DecisionRequest {
                state: "s".to_owned(),
                questions,
            })
            .unwrap()
            .rows_request
    };

    assert_eq!(
        rows_request(vec![choice_question("team", &options)]),
        rows_request(vec![
            choice_question("first_chunk", options.get(..27).unwrap()),
            choice_question("second_chunk", options.get(27..).unwrap()),
        ])
    );
}
