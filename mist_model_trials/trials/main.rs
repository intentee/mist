mod chat_prompt;
mod decision_codecs;
mod llguidance_token_constraint;
mod mist_fetch;
#[cfg(feature = "cuda")]
mod mist_serve;
mod published_checkpoint_validation;
mod qwen3_5_chat_prompt_renderer;
#[cfg(feature = "cuda")]
mod served_models;
mod token_byte_table;
mod tokenizer;

use std::process::ExitCode;

use mist_error_chain_message::error_chain_message::error_chain_message;
use mist_model_trials::model_trial::ModelTrial;
use mist_model_trials::model_trials_harness::ModelTrialsHarness;
use mist_supported_models::supported_models::SupportedModels;

fn main() -> ExitCode {
    ModelTrialsHarness {
        supported_models: SupportedModels::default(),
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
