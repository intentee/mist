use std::fs;
use std::sync::atomic::AtomicBool;

use tempfile::TempDir;

use mist_checkpoint_file_paths::checkpoint_file_path::CheckpointFilePath;
use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_cuda_checkpoint_quantizer::cuda_checkpoint_quantizer::CudaCheckpointQuantizer;
use mist_cuda_checkpoint_quantizer::cuda_checkpoint_quantizer_error::CudaCheckpointQuantizerError;
use mist_cuda_checkpoint_quantizer::measured_quantized_checkpoint::MeasuredQuantizedCheckpoint;
use mist_cuda_checkpoint_quantizer::quantizable_model::QuantizableModel;
use mist_cuda_device_release::cuda_device_release_error::CudaDeviceReleaseError;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_model_trials::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_model_trials_macros::model_trial;
use mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;
use mist_supported_models::supported_model::SupportedModel;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

#[model_trial(models = [Decision2Eos0_8bNvfp4], fixture = Checkpoint)]
fn quantizing_with_a_source_file_missing_from_disk_fails_and_leaves_no_directory(
    ProvisionedCheckpoint {
        file_paths,
        tokenizer: OpenedTokenizer {
            model_tokenizer, ..
        },
        ..
    }: &ProvisionedCheckpoint,
) {
    let supported_model = SupportedModel::Decision2(Box::new(Decision2Eos0_8bNvfp4::default()));
    let failed = TempDir::new_in(env!("CARGO_TARGET_TMPDIR")).and_then(|parent_directory| {
        let source_files = CheckpointFilePaths {
            files: file_paths
                .files
                .iter()
                .map(|CheckpointFilePath { role, path }| CheckpointFilePath {
                    role: *role,
                    path: if *role == CheckpointFileRole::Tokenizer {
                        parent_directory.path().join("absent-tokenizer.json")
                    } else {
                        path.clone()
                    },
                })
                .collect(),
        };
        let quantized = QuantizableModel::of(&supported_model).and_then(|model| {
            CudaCheckpointQuantizer {
                model: &model,
                source_files: &source_files,
                tokenizer: model_tokenizer,
                interrupted: &AtomicBool::new(false),
            }
            .quantize(&parent_directory.path().join("quantized"))
        });

        fs::read_dir(parent_directory.path()).map(|entries| FailedQuantization {
            quantized,
            entries_left: entries.count(),
        })
    });

    assert!(
        matches!(
            &failed,
            Ok(FailedQuantization {
                quantized: Err(CudaCheckpointQuantizerError::DeviceUseOrReleaseFailed(device_use_failure)),
                entries_left: 0,
            }) if matches!(
                **device_use_failure,
                CudaDeviceReleaseError::UseFailed(CudaCheckpointQuantizerError::FileNotCopied { .. })
            )
        ),
        "{failed:?}"
    );
}

#[derive(Debug)]
struct FailedQuantization {
    quantized: Result<MeasuredQuantizedCheckpoint, CudaCheckpointQuantizerError>,
    entries_left: usize,
}
