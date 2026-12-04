use std::fs;
use std::process::Command;

use tempfile::TempDir;

use mist_model_trials::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_model_trials_macros::model_trial;
use mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;

#[model_trial(models = [Decision2Eos0_8bNvfp4], fixture = Checkpoint)]
fn quantizing_into_an_existing_directory_exits_with_failure_and_leaves_it_untouched(
    ProvisionedCheckpoint {
        served_model_id, ..
    }: &ProvisionedCheckpoint,
) {
    let refused = TempDir::new_in(env!("CARGO_TARGET_TMPDIR")).and_then(|existing_directory| {
        fs::write(existing_directory.path().join("kept"), b"kept")
            .and_then(|()| {
                Command::new("setpriv")
                    .args(["--pdeathsig", "INT", "--"])
                    .arg(env!("CARGO_BIN_EXE_mist"))
                    .args(["quantize", served_model_id, "--checkpoint-directory"])
                    .arg(existing_directory.path())
                    .status()
            })
            .and_then(|status| {
                fs::read(existing_directory.path().join("kept")).and_then(|kept| {
                    fs::read_dir(existing_directory.path()).map(|entries| RefusedQuantization {
                        exit_code: status.code(),
                        entries_left: entries.count(),
                        kept,
                    })
                })
            })
    });

    assert!(
        matches!(
            &refused,
            Ok(RefusedQuantization {
                exit_code: Some(1),
                entries_left: 1,
                kept,
            }) if kept == b"kept"
        ),
        "{refused:?}"
    );
}

#[derive(Debug)]
struct RefusedQuantization {
    exit_code: Option<i32>,
    entries_left: usize,
    kept: Vec<u8>,
}
