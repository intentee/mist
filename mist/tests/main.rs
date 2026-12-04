mod calibration_records;
mod chat_prompt;
mod decision_codecs;
mod fetching_from_an_unreachable_hub_exits_with_failure;
#[cfg(feature = "cuda")]
mod interrupting_mist_quantize_exits_with_failure_and_leaves_no_directory;
mod llguidance_token_constraint;
mod mist_fetch;
#[cfg(feature = "cuda")]
mod mist_serve;
mod published_checkpoint_validation;
#[cfg(feature = "cuda")]
mod quantization_fidelity;
mod quantization_plans;
#[cfg(feature = "cuda")]
mod quantizing_into_an_existing_directory_exits_with_failure_and_leaves_it_untouched;
#[cfg(feature = "cuda")]
mod quantizing_with_a_source_file_missing_from_disk_fails_and_leaves_no_directory;
mod qwen_chat_prompt_renderer;
#[cfg(feature = "cuda")]
mod served_models;
#[cfg(feature = "cuda")]
mod serving_an_uncached_model_exits_with_failure;
mod token_byte_table;
mod tokenizer;

#[cfg(feature = "cuda")]
use std::path::Path;
use std::process::ExitCode;

use mist_error_chain_message::error_chain_message::error_chain_message;
use mist_model_trials::model_trial::ModelTrial;
use mist_model_trials::model_trials_harness::ModelTrialsHarness;
use mist_supported_models::supported_models::SupportedModels;

fn main() -> ExitCode {
    ModelTrialsHarness {
        supported_models: SupportedModels::default(),
        #[cfg(feature = "cuda")]
        mist_binary: Path::new(env!("CARGO_BIN_EXE_mist")),
        #[cfg(feature = "cuda")]
        temporary_directory: Path::new(env!("CARGO_TARGET_TMPDIR")),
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
