use std::fs;
use std::io;
use std::io::BufRead;
use std::io::BufReader;
use std::process::Command;
use std::process::Stdio;

use rustix::process;
use rustix::process::Pid;
use rustix::process::Signal;
use tempfile::TempDir;

use mist_cli_machine_readable_status_lines::mist_command_announcement::MistCommandAnnouncement;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_model_variant_decision2_eos_0_8b_nvfp4::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;

#[model_trial(models = [Decision2Eos0_8bNvfp4], fixture = Checkpoint)]
fn interrupting_mist_quantize_exits_with_failure_and_leaves_no_directory(
    ProvisionedCheckpoint {
        served_model_id, ..
    }: &ProvisionedCheckpoint,
) {
    let interrupted = TempDir::new_in(env!("CARGO_TARGET_TMPDIR")).and_then(|parent_directory| {
        Command::new("setpriv")
            .args(["--pdeathsig", "INT", "--"])
            .arg(env!("CARGO_BIN_EXE_mist"))
            .args(["quantize", served_model_id, "--checkpoint-directory"])
            .arg(parent_directory.path().join(served_model_id))
            .stdout(Stdio::piped())
            .spawn()
            .and_then(|mut quantization| {
                let mut announcement = String::new();

                quantization
                    .stdout
                    .take()
                    .map_or(Ok(0), |stdout| {
                        BufReader::new(stdout).read_line(&mut announcement)
                    })
                    .and_then(|_| {
                        process::kill_process(Pid::from_child(&quantization), Signal::INT)
                            .map_err(io::Error::from)
                    })
                    .or_else(|interrupt_error| {
                        quantization
                            .kill()
                            .and_then(|()| quantization.wait())
                            .and(Err(interrupt_error))
                    })
                    .and_then(|()| quantization.wait())
                    .and_then(|status| {
                        fs::read_dir(parent_directory.path()).map(|entries| {
                            InterruptedQuantization {
                                announcement,
                                exit_code: status.code(),
                                entries_left: entries.count(),
                            }
                        })
                    })
            })
    });

    assert!(
        matches!(
            &interrupted,
            Ok(InterruptedQuantization {
                announcement,
                exit_code: Some(1),
                entries_left: 0,
            }) if *announcement == format!(
                "{}\n",
                MistCommandAnnouncement::Quantizes { served_model_id }
            )
        ),
        "{interrupted:?}"
    );
}

#[derive(Debug)]
struct InterruptedQuantization {
    announcement: String,
    exit_code: Option<i32>,
    entries_left: usize,
}
