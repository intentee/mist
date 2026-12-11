use mist_dtype_i64::i64_dtype::I64Dtype;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_qwen4_checkpoint_schema::constants::END_OF_TEXT_TOKEN_ID;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_TOTAL_ROWS;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_ngram_hash::qwen4_ngram_hash_parameters::Qwen4NgramHashParameters;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

#[model_trial(fixture = Checkpoint)]
fn qwen4_bf16_reference_checkpoint_validates_against_schema_and_canonical_ngram_buffers(
    ProvisionedCheckpoint { file_paths, .. }: &ProvisionedCheckpoint,
) {
    let weight_shard_paths = file_paths.paths_for_role(CheckpointFileRole::WeightsShard);
    let schemas = Qwen4CheckpointPrecision::Bf16Reference.tensor_schemas();
    let validation_result =
        ValidatedSafetensorsCheckpoint::read_headers_and_validate(&schemas, &weight_shard_paths)
            .map_err(|error| format!("checkpoint schema validation failed: {error}"))
            .and_then(|checkpoint| {
                let multipliers = read_i64_tensor(
                    &checkpoint,
                    "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                )?;
                let head_offsets = read_i64_tensor(
                    &checkpoint,
                    "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
                )?;
                let head_vocab_sizes = read_i64_tensor(
                    &checkpoint,
                    "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                )?;
                let parameters = Qwen4NgramHashParameters::from_checkpoint_buffers(
                    &multipliers,
                    &head_offsets,
                    &head_vocab_sizes,
                    END_OF_TEXT_TOKEN_ID,
                    PLE_NGRAM_TOTAL_ROWS,
                )
                .map_err(|error| format!("invalid n-gram hash parameters: {error}"))?;
                parameters
                    .verify_matches_canonical()
                    .map_err(|error| format!("n-gram hash mismatch: {error}"))
            });

    assert!(
        validation_result.is_ok(),
        "Qwen4 checkpoint schema validation failed: {validation_result:?}"
    );
}

fn read_i64_tensor(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    name: &str,
) -> Result<Vec<i64>, String> {
    let tensor = checkpoint
        .tensor(name)
        .map_err(|error| format!("missing tensor {name}: {error}"))?;
    let bytes = tensor
        .read_bytes()
        .map_err(|error| format!("unreadable tensor {name}: {error}"))?;
    I64Dtype::decode_le_i64(&bytes)
        .ok_or_else(|| format!("tensor {name} bytes did not decode as little-endian i64"))
}
