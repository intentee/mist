use std::process::Command;

use tempfile::TempDir;

use mist_model_trials::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_model_trials_macros::model_trial;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

#[model_trial(models = [Qwen3_5_0_8b], fixture = Checkpoint)]
fn fetching_from_an_unreachable_hub_exits_with_failure(
    ProvisionedCheckpoint {
        served_model_id, ..
    }: &ProvisionedCheckpoint,
) {
    let status = TempDir::new().and_then(|empty_cache| {
        Command::new(env!("CARGO_BIN_EXE_mist"))
            .args(["fetch", served_model_id])
            .env("HF_ENDPOINT", "http://127.0.0.1:1")
            .env("HF_HUB_CACHE", empty_cache.path())
            .status()
    });

    assert!(
        matches!(&status, Ok(status) if status.code() == Some(1)),
        "{status:?}"
    );
}
