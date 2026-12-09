use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn grammar_never_allows_a_non_special_added_token_to_spell_its_text(
    ProvisionedCheckpoint {
        tokenizer: OpenedTokenizer { tokenizer_json, .. },
        ..
    }: &ProvisionedCheckpoint,
) {
    let think_start_token_id = 248_068;
    let think_start_allowed =
        TokenByteTable::new(tokenizer_json, 248_320).map(|token_byte_table| {
            LlguidanceTokenConstraintFactory::new(
                &token_byte_table,
                &EndOfGenerationTokenIds::new(248_046, []),
            )
            .map(|factory| {
                factory
                    .compile(&OutputGrammar::RegularExpression {
                        pattern: "<think>".to_owned(),
                    })
                    .map(|mut constraint| {
                        constraint
                            .compute_allowed_token_ids()
                            .map(|allowed_token_ids| {
                                allowed_token_ids.contains(think_start_token_id)
                            })
                    })
            })
        });

    assert!(
        matches!(&think_start_allowed, Ok(Ok(Ok(Ok(false))))),
        "{think_start_allowed:?}"
    );
}
