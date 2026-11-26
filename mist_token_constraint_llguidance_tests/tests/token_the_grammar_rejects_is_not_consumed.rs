use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_token_constraint_llguidance_tests::fixture_vocabulary_factory::fixture_vocabulary_factory;

#[test]
fn token_the_grammar_rejects_is_not_consumed() {
    assert!(matches!(
        fixture_vocabulary_factory()
            .unwrap()
            .compile(&OutputGrammar::RegularExpression {
                pattern: "[ab]+".to_owned()
            })
            .unwrap()
            .consume_token_id(2),
        Err(LlguidanceTokenConstraintError::TokenIdRejected { token_id: 2, .. })
    ));
}
