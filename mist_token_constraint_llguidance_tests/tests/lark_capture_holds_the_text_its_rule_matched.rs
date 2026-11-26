use mist_token_constraint::grammar_capture::GrammarCapture;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint_llguidance_tests::fixture_constraint::fixture_constraint;

#[test]
fn lark_capture_holds_the_text_its_rule_matched() {
    assert_eq!(
        fixture_constraint(
            &OutputGrammar::Lark {
                source: "start: \"{\" letters \"}\"\nletters[capture]: LETTERS\nLETTERS: /[abc]+/"
                    .to_owned()
            },
            &[4, 3, 2, 5]
        )
        .unwrap()
        .captures_after(0),
        [GrammarCapture {
            name: "letters".to_owned(),
            value: b"abc".to_vec()
        }]
    );
}
