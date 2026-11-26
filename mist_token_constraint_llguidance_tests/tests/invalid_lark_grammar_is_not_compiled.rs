use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_token_constraint_llguidance_tests::fixture_vocabulary_factory::fixture_vocabulary_factory;

#[test]
fn invalid_lark_grammar_is_not_compiled() {
    assert!(matches!(
        fixture_vocabulary_factory()
            .unwrap()
            .compile(&OutputGrammar::Lark {
                source: "start: (".to_owned()
            }),
        Err(LlguidanceTokenConstraintError::LarkGrammarNotCompilable(_))
    ));
}
