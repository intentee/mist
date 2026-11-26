use serde_json::json;

use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint_llguidance_tests::allowed_among_fixture_tokens::allowed_among_fixture_tokens;

#[test]
fn json_schema_object_starts_with_an_opening_brace() {
    assert_eq!(
        allowed_among_fixture_tokens(
            &OutputGrammar::JsonSchema {
                schema: json!({"type": "object"})
            },
            &[]
        )
        .unwrap(),
        [false, false, false, false, true, false, false]
    );
}
