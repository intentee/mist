use std::collections::BTreeSet;

use mist_huggingface_cache_lookup_tests::cached_qwen3_5_0_8b_file_path::cached_qwen3_5_0_8b_file_path;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

#[test]
fn non_special_added_tokens_are_never_generated_as_text() {
    let think_start_token_id = 248_068;
    let mut constraint = LlguidanceTokenConstraintFactory::new(
        &TokenByteTable::from_tokenizer_file(
            &cached_qwen3_5_0_8b_file_path(CheckpointFileRole::Tokenizer).unwrap(),
            248_320,
        )
        .unwrap(),
        &BTreeSet::from([248_046]),
    )
    .unwrap()
    .compile(&OutputGrammar::RegularExpression {
        pattern: "<think>".to_owned(),
    })
    .unwrap();

    assert!(
        !constraint
            .compute_allowed_token_ids()
            .unwrap()
            .contains(think_start_token_id)
    );
}
