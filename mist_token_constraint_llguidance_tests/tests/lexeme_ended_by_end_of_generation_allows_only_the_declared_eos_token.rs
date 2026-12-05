use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_byte_table::token_bytes::TokenBytes;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

#[test]
fn lexeme_ended_by_end_of_generation_allows_only_the_declared_eos_token() {
    let mut constraint = LlguidanceTokenConstraintFactory::new(
        &TokenByteTable {
            entries: vec![
                TokenBytes::text(b"a".to_vec()),
                TokenBytes::text(b"b".to_vec()),
                TokenBytes::Control {
                    content: "<|endoftext|>".to_owned(),
                },
                TokenBytes::Control {
                    content: "<|im_end|>".to_owned(),
                },
            ],
        },
        &EndOfGenerationTokenIds::new(3, [2]),
    )
    .unwrap()
    .compile(&OutputGrammar::Lark {
        source: "start: until_end \"b\"\nuntil_end[stop=\"\"]: /a*/".to_owned(),
    })
    .unwrap();

    constraint.consume_token_id(0).unwrap();

    let allowed_token_ids = constraint.compute_allowed_token_ids().unwrap();

    assert_eq!(
        [allowed_token_ids.contains(2), allowed_token_ids.contains(3)],
        [false, true]
    );
}
