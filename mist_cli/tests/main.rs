mod chat_prompt;
mod llguidance_token_constraint;
mod main_exits_with_failure_when_fetching_from_a_hub_nothing_listens_on;
mod mist_fetch;
mod qwen4_checkpoint_schema;
mod qwen_chat_prompt_renderer;
mod token_byte_table;
mod tokenizer;

use std::process::ExitCode;

use mist_end_to_end_check_harness::model_trial::ModelTrial;
use mist_end_to_end_check_harness::model_trials_harness::ModelTrialsHarness;
use mist_error_chain_message::error_chain_message::error_chain_message;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_qwen4_checkpoint_schema::qwen4_bf16_reference_repository_pin::qwen4_bf16_reference_repository_pin;

fn main() -> ExitCode {
    ModelTrialsHarness {
        served_model_id: SERVED_MODEL_ID,
        repository_pin: qwen4_bf16_reference_repository_pin(),
    }
    .run(inventory::iter::<ModelTrial>)
    .map_or_else(
        |error| {
            eprintln!("{}", error_chain_message(&error));

            ExitCode::FAILURE
        },
        |()| ExitCode::SUCCESS,
    )
}
