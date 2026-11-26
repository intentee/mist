use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint_llguidance_tests::allowed_among_fixture_tokens::allowed_among_fixture_tokens;

#[test]
fn regular_expression_allows_only_tokens_that_continue_a_match() {
    assert_eq!(
        allowed_among_fixture_tokens(
            &OutputGrammar::RegularExpression {
                pattern: "[ab]+".to_owned()
            },
            &[]
        )
        .unwrap(),
        [true, true, false, true, false, false, false]
    );
}
