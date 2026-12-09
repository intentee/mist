mod calibration_records;
mod chat_prompt;
mod decision_codecs;
mod declared_warmup_tokens;
#[cfg(feature = "cuda")]
mod interrupting_mist_quantize_exits_with_failure_and_leaves_no_directory;
mod llguidance_token_constraint;
mod main_exits_with_failure_when_fetching_from_a_hub_nothing_listens_on;
#[cfg(feature = "cuda")]
mod main_exits_with_failure_when_serving_an_uncached_model;
mod mist_fetch;
#[cfg(feature = "cuda")]
mod mist_serve;
mod published_checkpoint_validation;
#[cfg(feature = "cuda")]
mod quantization_fidelity;
mod quantization_plans;
#[cfg(feature = "cuda")]
mod quantizing_into_an_existing_directory_fails_and_leaves_it_untouched;
#[cfg(feature = "cuda")]
mod quantizing_with_a_source_file_missing_from_disk_fails_and_leaves_no_directory;
mod qwen_chat_prompt_renderer;
#[cfg(feature = "cuda")]
mod served_models;
mod token_byte_table;
mod tokenizer;

#[cfg(feature = "cuda")]
use std::path::Path;
use std::process::ExitCode;

use mist_end_to_end_check_harness::model_trial::ModelTrial;
use mist_end_to_end_check_harness::model_trials_harness::ModelTrialsHarness;
use mist_error_chain_message::error_chain_message::error_chain_message;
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
