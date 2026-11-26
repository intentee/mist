use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint_llguidance_tests::allowed_among_fixture_tokens::allowed_among_fixture_tokens;

#[test]
fn lark_grammar_allows_only_its_terminals() {
    assert_eq!(
        allowed_among_fixture_tokens(
            &OutputGrammar::Lark {
                source: r#"start: "c" | "ab""#.to_owned()
            },
            &[]
        )
        .unwrap(),
        [true, false, true, true, false, false, false]
    );
}
