use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint_llguidance_tests::allowed_among_fixture_tokens::allowed_among_fixture_tokens;

#[test]
fn end_of_generation_token_is_allowed_once_the_grammar_accepts() {
    assert_eq!(
        allowed_among_fixture_tokens(
            &OutputGrammar::RegularExpression {
                pattern: "[ab]+".to_owned()
            },
            &[0]
        )
        .unwrap(),
        [true, true, false, true, false, false, true]
    );
}
