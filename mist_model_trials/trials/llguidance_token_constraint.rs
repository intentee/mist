use std::collections::BTreeSet;

use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_trials::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_model_trials_macros::model_trial;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn non_special_added_tokens_are_never_generated_as_text(
    ProvisionedCheckpoint { file_paths, .. }: &ProvisionedCheckpoint,
) {
    let think_start_token_id = 248_068;
    let think_start_allowed = file_paths
        .single_path_for_role(CheckpointFileRole::Tokenizer)
        .map(|tokenizer_path| {
            TokenByteTable::from_tokenizer_file(&tokenizer_path, 248_320).map(|token_byte_table| {
                LlguidanceTokenConstraintFactory::new(&token_byte_table, &BTreeSet::from([248_046]))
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
            })
        });

    assert!(
        matches!(&think_start_allowed, Ok(Ok(Ok(Ok(Ok(false)))))),
        "{think_start_allowed:?}"
    );
}
