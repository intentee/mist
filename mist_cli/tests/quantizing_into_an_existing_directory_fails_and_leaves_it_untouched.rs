use std::fs;

use tempfile::TempDir;

use mist_atomic_directory_creation::staged_directory_error::StagedDirectoryError;
use mist_cli::mist_command_error::MistCommandError;
use mist_cli::mist_quantize::MistQuantize;
use mist_cuda_checkpoint_quantizer::cuda_checkpoint_quantizer_error::CudaCheckpointQuantizerError;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_model_variant_decision2_eos_0_8b_nvfp4::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;

#[model_trial(models = [Decision2Eos0_8bNvfp4], fixture = Checkpoint)]
fn quantizing_into_an_existing_directory_fails_and_leaves_it_untouched(
    ProvisionedCheckpoint {
        served_model_id, ..
    }: &ProvisionedCheckpoint,
) {
    let refused = TempDir::new_in(env!("CARGO_TARGET_TMPDIR")).and_then(|existing_directory| {
        fs::write(existing_directory.path().join("kept"), b"kept").and_then(|()| {
            let quantized = MistQuantize {
                served_model_id,
                checkpoint_directory: existing_directory.path(),
            }
            .run();

            fs::read(existing_directory.path().join("kept")).and_then(|kept| {
                fs::read_dir(existing_directory.path()).map(|entries| RefusedQuantization {
                    quantized,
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
                quantized: Err(MistCommandError::QuantizationFailed(source)),
                entries_left: 1,
                kept,
            }) if kept == b"kept"
                && matches!(**source, CudaCheckpointQuantizerError::CheckpointNotStaged(
                        StagedDirectoryError::TargetDirectoryExists { .. }
                    ))
        ),
        "{refused:?}"
    );
}

#[derive(Debug)]
struct RefusedQuantization {
    quantized: Result<(), MistCommandError>,
    entries_left: usize,
    kept: Vec<u8>,
}
