use std::fs;
use std::process::Command;

use tempfile::TempDir;

use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_qwen4_checkpoint_schema::qwen4_nvfp4_repository_pin::qwen4_nvfp4_repository_pin;

#[model_trial(fixture = Checkpoint)]
fn fetching_a_cached_model_succeeds(
    ProvisionedCheckpoint {
        served_model_id, ..
    }: &ProvisionedCheckpoint,
) {
    let pin = qwen4_nvfp4_repository_pin();
    let status = TempDir::new().and_then(|cache| {
        let snapshot_dir = cache
            .path()
            .join(format!("models--{}--{}", pin.owner, pin.repository_name))
            .join("snapshots")
            .join(pin.commit_sha);

        for CheckpointFile {
            path_in_checkpoint, ..
        } in pin.files
        {
            let file_path = snapshot_dir.join(path_in_checkpoint);

            if let Some(parent) = file_path.parent() {
                fs::create_dir_all(parent)?;
            }

            fs::write(file_path, [])?;
        }

        Command::new(env!("CARGO_BIN_EXE_mist"))
            .args(["fetch", served_model_id])
            .env("HF_HUB_CACHE", cache.path())
            .status()
    });

    assert!(
        matches!(&status, Ok(status) if status.success()),
        "{status:?}"
    );
}
