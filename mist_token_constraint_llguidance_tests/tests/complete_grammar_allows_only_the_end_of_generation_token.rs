use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint_llguidance_tests::allowed_among_fixture_tokens::allowed_among_fixture_tokens;

#[test]
fn complete_grammar_allows_only_the_end_of_generation_token() {
    assert_eq!(
        allowed_among_fixture_tokens(
            &OutputGrammar::RegularExpression {
                pattern: "a".to_owned()
            },
            &[0]
        )
        .unwrap(),
        [false, false, false, false, false, false, true]
    );
}
