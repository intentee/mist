use std::error::Error;
use std::fmt::Debug;
use std::num::NonZeroU32;
use std::sync::Arc;

use serde_json::json;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_backend::backend_step::BackendStep;
use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
use mist_backend_qwen4_cuda::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;
use mist_backend_qwen4_cuda_tests::loaded_tiny_qwen4_backend::LoadedTinyQwen4Backend;
use mist_backend_qwen4_cuda_tests::synthetic_qwen4_checkpoint::SyntheticQwen4Checkpoint;
use mist_backend_qwen4_cuda_tests::synthetic_tensor_mutation::SyntheticTensorMutation;
use mist_backend_qwen4_cuda_tests::tiny_qwen4_dimensions::tiny_qwen4_dimensions;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_generation_http_server::cuda_generation_server_specification::CudaGenerationServerSpecification;
use mist_cuda_loaded_engine::loaded_cuda_engine::LoadedCudaEngine;
use mist_cuda_loaded_engine::loaded_cuda_engine_error::LoadedCudaEngineError;
use mist_cuda_loaded_engine::loaded_cuda_engine_specification::LoadedCudaEngineSpecification;
use mist_cuda_opened_device_with_kernels::cuda_serving_device::CudaServingDevice;
use mist_device_profile::device_profile::DeviceProfile;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_dtype_u8::u8_dtype::U8Dtype;
use mist_http_test_client::event_stream_response::EventStreamResponse;
use mist_http_test_client::json_response::JsonResponse;
use mist_http_test_client::server_sent_data::ServerSentData;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_f64_reference::qwen4_reference_dimensions::Qwen4ReferenceDimensions;
use mist_qwen4_f64_reference::qwen4_reference_model::Qwen4ReferenceModel;
use mist_qwen4_f64_reference::qwen4_reference_precision::Qwen4ReferencePrecision;
use mist_qwen4_fidelity_metrics::fidelity_summary::FidelitySummary;
use mist_qwen4_fidelity_metrics::full_logit_comparison::FullLogitComparison;
use mist_qwen4_fidelity_metrics::token_fidelity_observation::TokenFidelityObservation;
use mist_supported_devices::supported_devices::SupportedDevices;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

fn build_ascii_synthetic_checkpoint(
    dims: &Qwen4ModelDimensions,
    precision: Qwen4CheckpointPrecision,
    seed: u64,
) -> Result<SyntheticQwen4Checkpoint, Box<dyn Error>> {
    let hidden = dims.hidden_size.get() as usize;
    let vocab = dims.vocabulary_size.get() as usize;
    let mut lm_head_f32 = vec![0.0_f32; vocab.saturating_mul(hidden)];
    for value in lm_head_f32
        .iter_mut()
        .skip(97_usize.saturating_mul(hidden))
        .take(hidden)
    {
        *value = 1.0;
    }
    Ok(SyntheticQwen4Checkpoint::build_with_mutation(
        dims,
        precision,
        seed,
        Some(&SyntheticTensorMutation::Replace {
            name: "lm_head.weight",
            shape: vec![vocab as u64, hidden as u64],
            dtype: &Bf16Dtype,
            bytes: Bf16Dtype.encode_from_f32(&lm_head_f32),
        }),
    )?)
}

fn ensure(condition: bool, message: &str) -> TestResult {
    if condition {
        Ok(())
    } else {
        Err(message.into())
    }
}

fn ensure_eq<TValue: PartialEq + Debug>(
    actual: &TValue,
    expected: &TValue,
    label: &str,
) -> TestResult {
    if actual == expected {
        Ok(())
    } else {
        Err(format!("{label}: actual={actual:?} expected={expected:?}").into())
    }
}

fn make_invalid_step(
    slot: u32,
    pages_source: SequencePagesSource,
    tokens: Vec<u32>,
    recurrent_state_source: RecurrentStateSource,
) -> BackendStep {
    BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: slot,
            pages_source,
            first_new_token_position: 0,
            new_token_ids: tokens,
            readout: SequenceReadout::Nothing,
            recurrent_state_source,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    }
}

fn reference_dimensions_of(
    &Qwen4ModelDimensions {
        vocabulary_size,
        hidden_size,
        layer_count,
        hyper_connection_stream_count,
        hyper_connection_low_rank,
        linear_attention_key_head_count,
        linear_attention_value_head_count,
        linear_attention_key_head_dim,
        linear_attention_value_head_dim,
        linear_attention_conv_kernel_size,
        full_attention_query_head_count,
        full_attention_kv_head_count,
        full_attention_head_dim,
        full_attention_rotary_dim,
        indexer_query_head_count,
        indexer_head_dim,
        indexer_compress_ratio,
        indexer_key_block_budget,
        rope_theta,
        routed_expert_count,
        active_expert_count,
        routed_expert_intermediate_size,
        shared_expert_intermediate_size,
        ple_layer_index,
        ple_embedding_dim,
        ple_conv_kernel_size,
        ple_conv_dilation,
        ple_shard_count,
        eos_token_id,
        rms_norm_epsilon,
    }: &Qwen4ModelDimensions,
) -> Qwen4ReferenceDimensions {
    Qwen4ReferenceDimensions {
        vocabulary_size,
        hidden_size,
        layer_count,
        full_attention_interval: NonZeroU32::MIN.saturating_add(3),
        hyper_connection_stream_count,
        hyper_connection_lowrank: hyper_connection_low_rank,
        linear_attention_key_head_count,
        linear_attention_value_head_count,
        linear_attention_key_head_dim,
        linear_attention_value_head_dim,
        linear_attention_conv_kernel_size,
        qsa_query_head_count: full_attention_query_head_count,
        qsa_kv_head_count: full_attention_kv_head_count,
        qsa_head_dim: full_attention_head_dim,
        qsa_rotary_dim: full_attention_rotary_dim,
        qsa_indexer_head_count: indexer_query_head_count,
        qsa_indexer_head_dim: indexer_head_dim,
        qsa_indexer_compress_ratio: indexer_compress_ratio,
        qsa_indexer_budget_tokens: indexer_key_block_budget.saturating_mul(indexer_compress_ratio),
        rope_theta: f64::from(rope_theta),
        routed_expert_count,
        experts_per_token: active_expert_count,
        moe_intermediate_size: routed_expert_intermediate_size,
        shared_expert_intermediate_size,
        ple_layer_index,
        ple_embed_dim: ple_embedding_dim,
        ple_conv_kernel_size,
        ple_conv_dilation,
        ple_shard_count,
        eos_token_id,
        rms_norm_epsilon: f64::from(rms_norm_epsilon),
    }
}

fn run_tier1_reference_parity_check(
    precision: Qwen4CheckpointPrecision,
    seed: u64,
    min_top_one_agreement: f64,
    max_mean_kld: f64,
    max_abs_logit_error: f64,
) -> TestResult {
    let dims = tiny_qwen4_dimensions();
    let synthetic = SyntheticQwen4Checkpoint::build(&dims, precision, seed)?;
    let reference_precision = match precision {
        Qwen4CheckpointPrecision::Bf16Reference => Qwen4ReferencePrecision::Bf16,
        Qwen4CheckpointPrecision::Nvfp4Mixed => Qwen4ReferencePrecision::Nvfp4RoutedExperts,
    };
    let reference_model = Qwen4ReferenceModel::load(
        &synthetic.checkpoint,
        reference_dimensions_of(&dims),
        reference_precision,
    )?;

    let tokens: [u32; 10] = [1, 7, 13, 2, 19, 5, 11, 3, 23, 8];
    let reference_logits = reference_model.forward_sequence(&tokens)?;
    let mut loaded = LoadedTinyQwen4Backend::load(precision, seed)?;
    let mut observations: Vec<TokenFidelityObservation> = Vec::with_capacity(tokens.len());

    let prefill_out = loaded.backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0, 1],
                recurrent_state_pages: Vec::new(),
            },
            first_new_token_position: 0,
            new_token_ids: tokens.iter().copied().take(6).collect(),
            readout: SequenceReadout::EveryNewTokenLogits,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    let prefill_seq = prefill_out
        .sequences
        .first()
        .ok_or("missing prefill readout")?;
    for (ref_row, served_row) in reference_logits.iter().take(6).zip(&prefill_seq.vectors) {
        observations.push(FullLogitComparison::compute(ref_row, served_row)?);
    }

    for (offset, &token_id) in tokens.iter().skip(6).enumerate() {
        let pos = 6_usize.saturating_add(offset);
        let decode_out = loaded.backend.run_step(&BackendStep {
            sequences: vec![ScheduledSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Resident,
                first_new_token_position: u32::try_from(pos)?,
                new_token_ids: vec![token_id],
                readout: SequenceReadout::LastNewTokenLogits,
                recurrent_state_source: RecurrentStateSource::Resident,
                recurrent_state_snapshot_saves: Vec::new(),
            }],
        })?;
        let served_row = decode_out
            .sequences
            .first()
            .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
            .ok_or("missing decode readout vector")?;
        let ref_row = reference_logits
            .get(pos)
            .ok_or("missing reference logit row")?;
        observations.push(FullLogitComparison::compute(ref_row, served_row)?);
    }

    let summary = FidelitySummary::from_observations(&observations)?;
    let worst_abs_error = observations
        .iter()
        .filter_map(
            |&TokenFidelityObservation {
                 max_absolute_logit_error,
                 ..
             }| max_absolute_logit_error,
        )
        .fold(0.0_f64, f64::max);

    LoadedTinyQwen4Backend::close_kernels(loaded.backend.unload()?)?;

    ensure(
        summary.top_one_agreement_rate >= min_top_one_agreement,
        &format!(
            "precision={precision:?}: top-1 agreement was {}, expected >= {min_top_one_agreement} (mean_kld={}, worst_abs_err={worst_abs_error})",
            summary.top_one_agreement_rate, summary.mean_kl_divergence
        ),
    )?;
    ensure(
        summary.mean_kl_divergence <= max_mean_kld,
        &format!(
            "precision={precision:?}: mean KLD {} exceeded {max_mean_kld} (worst_abs_err={worst_abs_error})",
            summary.mean_kl_divergence
        ),
    )?;
    ensure(
        worst_abs_error <= max_abs_logit_error,
        &format!(
            "precision={precision:?}: max abs logit error {worst_abs_error} exceeded {max_abs_logit_error} (mean_kld={})",
            summary.mean_kl_divergence
        ),
    )?;
    Ok(())
}

fn verify_bf16_continuation_and_readouts(backend: &mut Qwen4CudaBackend) -> TestResult {
    let continued = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Resident,
            first_new_token_position: 10,
            new_token_ids: vec![4, 8, 12, 16, 20, 24, 28, 32, 36, 40],
            readout: SequenceReadout::EveryNewTokenLogits,
            recurrent_state_source: RecurrentStateSource::Resident,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    let continued_seq = continued
        .sequences
        .first()
        .ok_or("missing continued sequence")?;
    ensure_eq(&continued_seq.vectors.len(), &10, "continued vectors")?;

    let mixed_decode = backend.run_step(&BackendStep {
        sequences: vec![
            ScheduledSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Resident,
                first_new_token_position: 20,
                new_token_ids: vec![5],
                readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
                recurrent_state_source: RecurrentStateSource::Resident,
                recurrent_state_snapshot_saves: Vec::new(),
            },
            ScheduledSequence {
                sequence_slot: 2,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![0, 3],
                    recurrent_state_pages: Vec::new(),
                },
                first_new_token_position: 10,
                new_token_ids: vec![6],
                readout: SequenceReadout::LastNewTokenLogits,
                recurrent_state_source: RecurrentStateSource::Snapshot {
                    snapshot_kv_pages: vec![1],
                },
                recurrent_state_snapshot_saves: Vec::new(),
            },
        ],
    })?;
    let mixed_first = mixed_decode
        .sequences
        .first()
        .ok_or("missing mixed first")?;
    let mixed_second = mixed_decode
        .sequences
        .get(1)
        .ok_or("missing mixed second")?;
    ensure_eq(
        &mixed_first.highest_vocabulary_logits.len(),
        &1,
        "mixed first highest",
    )?;
    ensure_eq(&mixed_second.vectors.len(), &1, "mixed second vectors")?;
    verify_bf16_argmax_and_nothing_steps(backend)
}

fn verify_bf16_argmax_and_nothing_steps(backend: &mut Qwen4CudaBackend) -> TestResult {
    let argmax_only = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Resident,
            first_new_token_position: 21,
            new_token_ids: vec![9],
            readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
            recurrent_state_source: RecurrentStateSource::Resident,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    let argmax_hit = argmax_only
        .sequences
        .first()
        .and_then(
            |SequenceReadoutOutput {
                 highest_vocabulary_logits,
                 ..
             }| highest_vocabulary_logits.first(),
        )
        .ok_or("missing argmax readout")?;
    ensure(
        matches!(argmax_hit, HighestLogit::Finite(_)),
        "argmax readout must be finite",
    )?;

    let nothing_step = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Resident,
            first_new_token_position: 22,
            new_token_ids: vec![10],
            readout: SequenceReadout::Nothing,
            recurrent_state_source: RecurrentStateSource::Resident,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    let nothing_seq = nothing_step
        .sequences
        .first()
        .ok_or("missing nothing sequence")?;
    ensure_eq(&nothing_seq.vectors.len(), &0, "nothing vectors")?;
    ensure_eq(
        &nothing_seq.highest_vocabulary_logits.len(),
        &0,
        "nothing highest",
    )?;
    Ok(())
}

fn assert_load_fails_without_leak(
    precision: Qwen4CheckpointPrecision,
    mutation: &SyntheticTensorMutation,
    label: &str,
) -> TestResult {
    let dims = tiny_qwen4_dimensions();
    let capacity = LoadedTinyQwen4Backend::tiny_capacity();
    let vocab = Arc::new(AllowedTokenIdSet::every_token_id_below(
        dims.vocabulary_size,
    ));
    let synth =
        SyntheticQwen4Checkpoint::build_with_mutation(&dims, precision, 41, Some(mutation))?;
    let outcome = Qwen4CudaBackend::load(
        LoadedTinyQwen4Backend::open_kernels()?,
        &synth.checkpoint,
        dims,
        precision,
        capacity,
        vocab,
    );
    ensure(outcome.is_err(), label)?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

type TestResult = Result<(), Box<dyn Error>>;

#[derive(Debug)]
struct TinyDeviceBudget;

impl DeviceProfile for TinyDeviceBudget {
    fn device_name(&self) -> &'static str {
        "tiny"
    }

    fn host_pinned_memory_budget_bytes(&self) -> u64 {
        1
    }

    fn memory_budget_bytes(&self) -> u64 {
        1
    }
}

#[test]
fn canonical_qwen4_35b_a3b_dimensions_are_valid() {
    let dims = Qwen4ModelDimensions::qwen4_35b_a3b();
    assert_eq!(dims.layer_count.get(), 40);
    assert_eq!(dims.hidden_size.get(), 2_048);
    assert_eq!(dims.vocabulary_size.get(), 248_320);
}

#[test]
fn bf16_qwen4_backend_runs_prefill_and_snapshot_restore() -> TestResult {
    let dims = tiny_qwen4_dimensions();
    let LoadedTinyQwen4Backend {
        synthetic: _synth,
        vocabulary_token_ids: vocab,
        mut backend,
    } = LoadedTinyQwen4Backend::load(Qwen4CheckpointPrecision::Bf16Reference, 11)?;

    ensure_eq(
        &backend.embedding_row_count(),
        &dims.vocabulary_size.get(),
        "embedding_row_count",
    )?;
    ensure_eq(backend.vocabulary_token_ids(), &vocab, "vocab")?;
    ensure(
        backend.profile().memory_footprint.host_pinned_memory_bytes > 0,
        "host_pinned_memory_bytes must be positive",
    )?;
    ensure(
        backend
            .profile()
            .memory_footprint
            .bytes_per_recurrent_state_slot
            > 0,
        "bytes_per_recurrent_state_slot must be positive",
    )?;

    let empty = backend.run_step(&BackendStep {
        sequences: Vec::new(),
    })?;
    ensure_eq(&empty.sequences.len(), &0, "empty step sequences")?;

    let prompt: Vec<u32> = vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
    let prefill = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0, 1],
                recurrent_state_pages: Vec::new(),
            },
            first_new_token_position: 0,
            new_token_ids: prompt.clone(),
            readout: SequenceReadout::LastNewTokenLogits,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: vec![
                RecurrentStateSnapshotSave {
                    token_count: 4,
                    snapshot_kv_pages: vec![0],
                },
                RecurrentStateSnapshotSave {
                    token_count: 10,
                    snapshot_kv_pages: vec![1],
                },
            ],
        }],
    })?;
    let prefill_logits = prefill
        .sequences
        .first()
        .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
        .ok_or("missing prefill logits")?;
    ensure(
        prefill_logits.iter().all(|logit| logit.is_finite()),
        "prefill logits must be finite",
    )?;

    let tail_tokens = prompt.get(4..).ok_or("missing prompt tail")?.to_vec();
    let restored = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 1,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0, 2],
                recurrent_state_pages: Vec::new(),
            },
            first_new_token_position: 4,
            new_token_ids: tail_tokens,
            readout: SequenceReadout::LastNewTokenLogits,
            recurrent_state_source: RecurrentStateSource::Snapshot {
                snapshot_kv_pages: vec![0],
            },
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    let restored_logits = restored
        .sequences
        .first()
        .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
        .ok_or("missing restored logits")?;
    ensure_eq(
        prefill_logits,
        restored_logits,
        "snapshot restore at token 4 must match uninterrupted prefill",
    )?;

    verify_bf16_continuation_and_readouts(&mut backend)?;
    LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    Ok(())
}

#[test]
fn nvfp4_mixed_qwen4_backend_runs_with_fp8_host_ple_and_matches_argmax() -> TestResult {
    let LoadedTinyQwen4Backend {
        synthetic: _synth,
        vocabulary_token_ids: vocab,
        mut backend,
    } = LoadedTinyQwen4Backend::load(Qwen4CheckpointPrecision::Nvfp4Mixed, 29)?;

    let prefill_logits = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0],
                recurrent_state_pages: Vec::new(),
            },
            first_new_token_position: 0,
            new_token_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
            readout: SequenceReadout::LastNewTokenLogits,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    let logit_vec = prefill_logits
        .sequences
        .first()
        .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
        .ok_or("missing nvfp4 prefill logits")?;
    let expected_highest =
        HighestLogit::of_logits(logit_vec.clone(), |token_id| vocab.contains(token_id))?;

    let prefill_argmax = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 1,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![1],
                recurrent_state_pages: Vec::new(),
            },
            first_new_token_position: 0,
            new_token_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
            readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    let actual_highest = prefill_argmax
        .sequences
        .first()
        .and_then(
            |SequenceReadoutOutput {
                 highest_vocabulary_logits,
                 ..
             }| highest_vocabulary_logits.first(),
        )
        .ok_or("missing nvfp4 prefill argmax")?;
    ensure_eq(actual_highest, &expected_highest, "nvfp4 argmax")?;

    for step_idx in 0_u32..2 {
        let decode = backend.run_step(&BackendStep {
            sequences: vec![ScheduledSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Resident,
                first_new_token_position: 8_u32.saturating_add(step_idx),
                new_token_ids: vec![12_u32.saturating_add(step_idx)],
                readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
                recurrent_state_source: RecurrentStateSource::Resident,
                recurrent_state_snapshot_saves: Vec::new(),
            }],
        })?;
        let decode_hit = decode
            .sequences
            .first()
            .and_then(
                |SequenceReadoutOutput {
                     highest_vocabulary_logits,
                     ..
                 }| highest_vocabulary_logits.first(),
            )
            .ok_or("missing nvfp4 decode argmax")?;
        ensure(
            matches!(decode_hit, HighestLogit::Finite(_)),
            "decode argmax must be finite",
        )?;
    }

    LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    Ok(())
}

#[test]
fn invalid_configuration_and_steps_fail_cleanly_without_leaking() -> TestResult {
    let dims = tiny_qwen4_dimensions();
    let capacity = LoadedTinyQwen4Backend::tiny_capacity();
    let synth = SyntheticQwen4Checkpoint::build(&dims, Qwen4CheckpointPrecision::Bf16Reference, 7)?;
    let vocab = Arc::new(AllowedTokenIdSet::every_token_id_below(
        dims.vocabulary_size,
    ));

    let mut bad_dims = dims;
    bad_dims.rms_norm_epsilon = 0.0;
    ensure(
        matches!(
            Qwen4CudaBackend::load(
                LoadedTinyQwen4Backend::open_kernels()?,
                &synth.checkpoint,
                bad_dims,
                Qwen4CheckpointPrecision::Bf16Reference,
                capacity,
                Arc::clone(&vocab),
            ),
            Err(Qwen4CudaBackendError::InvalidConfiguration { .. })
        ),
        "bad dims must return InvalidConfiguration",
    )?;
    CudaDevice::verify_only_visible_released()?;

    let mut bad_cap = capacity;
    bad_cap.tokens_per_kv_page = NonZeroU32::MIN.saturating_add(4);
    ensure(
        matches!(
            Qwen4CudaBackend::load(
                LoadedTinyQwen4Backend::open_kernels()?,
                &synth.checkpoint,
                dims,
                Qwen4CheckpointPrecision::Bf16Reference,
                bad_cap,
                Arc::clone(&vocab),
            ),
            Err(Qwen4CudaBackendError::InvalidConfiguration { .. })
        ),
        "bad capacity must return InvalidConfiguration",
    )?;
    CudaDevice::verify_only_visible_released()?;

    let mut backend = Qwen4CudaBackend::load(
        LoadedTinyQwen4Backend::open_kernels()?,
        &synth.checkpoint,
        dims,
        Qwen4CheckpointPrecision::Bf16Reference,
        capacity,
        vocab,
    )?;

    let assigned_zero = || SequencePagesSource::Assigned {
        kv_pages: vec![0],
        recurrent_state_pages: Vec::new(),
    };
    let invalid_steps = [
        make_invalid_step(99, assigned_zero(), vec![1], RecurrentStateSource::Zeroed),
        make_invalid_step(0, assigned_zero(), Vec::new(), RecurrentStateSource::Zeroed),
        make_invalid_step(0, assigned_zero(), vec![999], RecurrentStateSource::Zeroed),
        make_invalid_step(
            0,
            SequencePagesSource::Resident,
            vec![1],
            RecurrentStateSource::Zeroed,
        ),
        make_invalid_step(
            0,
            SequencePagesSource::Assigned {
                kv_pages: vec![99],
                recurrent_state_pages: Vec::new(),
            },
            vec![1],
            RecurrentStateSource::Zeroed,
        ),
        make_invalid_step(
            0,
            assigned_zero(),
            vec![1],
            RecurrentStateSource::Snapshot {
                snapshot_kv_pages: vec![99],
            },
        ),
    ];

    for step in invalid_steps {
        ensure(
            matches!(
                backend.run_step(&step),
                Err(Qwen4CudaBackendError::InvalidStep { .. })
            ),
            "invalid step must return InvalidStep",
        )?;
    }

    LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    Ok(())
}

#[test]
fn empty_vocab_step_fails_cleanly() -> TestResult {
    let dims = tiny_qwen4_dimensions();
    let capacity = LoadedTinyQwen4Backend::tiny_capacity();
    let synth =
        SyntheticQwen4Checkpoint::build(&dims, Qwen4CheckpointPrecision::Bf16Reference, 17)?;
    let empty_vocab = Arc::new(AllowedTokenIdSet {
        bit_words: Vec::new(),
    });
    let mut backend = Qwen4CudaBackend::load(
        LoadedTinyQwen4Backend::open_kernels()?,
        &synth.checkpoint,
        dims,
        Qwen4CheckpointPrecision::Bf16Reference,
        capacity,
        empty_vocab,
    )?;

    let highest_only = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0],
                recurrent_state_pages: Vec::new(),
            },
            first_new_token_position: 0,
            new_token_ids: vec![1, 2],
            readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    });
    ensure(
        matches!(highest_only, Err(Qwen4CudaBackendError::InvalidStep { .. })),
        "empty vocab highest-only step must return InvalidStep",
    )?;

    let mixed_full_first = backend.run_step(&BackendStep {
        sequences: vec![
            ScheduledSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![0],
                    recurrent_state_pages: Vec::new(),
                },
                first_new_token_position: 0,
                new_token_ids: vec![1],
                readout: SequenceReadout::LastNewTokenLogits,
                recurrent_state_source: RecurrentStateSource::Zeroed,
                recurrent_state_snapshot_saves: Vec::new(),
            },
            ScheduledSequence {
                sequence_slot: 1,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![1],
                    recurrent_state_pages: Vec::new(),
                },
                first_new_token_position: 0,
                new_token_ids: vec![2],
                readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
                recurrent_state_source: RecurrentStateSource::Zeroed,
                recurrent_state_snapshot_saves: Vec::new(),
            },
        ],
    });
    ensure(
        matches!(
            mixed_full_first,
            Err(Qwen4CudaBackendError::InvalidStep { .. })
        ),
        "empty vocab mixed step must return InvalidStep",
    )?;

    LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    Ok(())
}

#[test]
fn non_finite_logits_report_lowest_non_finite_token() -> TestResult {
    let dims = tiny_qwen4_dimensions();
    let capacity = LoadedTinyQwen4Backend::tiny_capacity();
    let nan_synth = SyntheticQwen4Checkpoint::build_with_mutation(
        &dims,
        Qwen4CheckpointPrecision::Bf16Reference,
        19,
        Some(&SyntheticTensorMutation::FillBf16Nan {
            name: "lm_head.weight",
        }),
    )?;
    let full_vocab = Arc::new(AllowedTokenIdSet::every_token_id_below(
        dims.vocabulary_size,
    ));
    let mut nan_backend = Qwen4CudaBackend::load(
        LoadedTinyQwen4Backend::open_kernels()?,
        &nan_synth.checkpoint,
        dims,
        Qwen4CheckpointPrecision::Bf16Reference,
        capacity,
        full_vocab,
    )?;
    let nan_step = nan_backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0],
                recurrent_state_pages: Vec::new(),
            },
            first_new_token_position: 0,
            new_token_ids: vec![3],
            readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    let nan_hit = nan_step
        .sequences
        .first()
        .and_then(
            |SequenceReadoutOutput {
                 highest_vocabulary_logits,
                 ..
             }| highest_vocabulary_logits.first(),
        )
        .ok_or("missing nan argmax output")?;
    ensure_eq(
        nan_hit,
        &HighestLogit::NonFinite {
            lowest_non_finite_token_id: 0,
        },
        "NaN lm_head must produce NonFinite at token 0",
    )?;
    LoadedTinyQwen4Backend::close_kernels(nan_backend.unload()?)?;
    Ok(())
}

#[test]
fn corrupt_ple_checkpoints_fail_cleanly_and_release_all_gpu_memory() -> TestResult {
    let bf16 = Qwen4CheckpointPrecision::Bf16Reference;
    let nvfp4 = Qwen4CheckpointPrecision::Nvfp4Mixed;
    let cases: [(Qwen4CheckpointPrecision, SyntheticTensorMutation, &str); 8] = [
        (
            bf16,
            SyntheticTensorMutation::Replace {
                name: "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                shape: vec![3],
                dtype: &U8Dtype,
                bytes: vec![0, 1, 2],
            },
            "odd-length layer_multipliers",
        ),
        (
            bf16,
            SyntheticTensorMutation::Remove {
                name: "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
            },
            "missing layer_multipliers",
        ),
        (
            bf16,
            SyntheticTensorMutation::Remove {
                name: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            },
            "missing shard_0",
        ),
        (
            bf16,
            SyntheticTensorMutation::Replace {
                name: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                shape: Vec::new(),
                dtype: &U8Dtype,
                bytes: vec![0],
            },
            "scalar shard_0",
        ),
        (
            bf16,
            SyntheticTensorMutation::Remove {
                name: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
            },
            "missing BF16 shard_1",
        ),
        (
            bf16,
            SyntheticTensorMutation::Replace {
                name: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
                shape: vec![3],
                dtype: &U8Dtype,
                bytes: vec![0, 1, 2],
            },
            "invalid BF16 shard_1 byte length",
        ),
        (
            bf16,
            SyntheticTensorMutation::TruncateTensorAfterValidation {
                name: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
            },
            "truncated BF16 shard_1",
        ),
        (
            nvfp4,
            SyntheticTensorMutation::Remove {
                name: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
            },
            "missing nvfp4 PLE weight_scale",
        ),
    ];

    for (precision, mutation, label) in &cases {
        assert_load_fails_without_leak(*precision, mutation, label)?;
    }
    Ok(())
}

#[test]
fn corrupt_weight_checkpoints_fail_cleanly_and_release_all_gpu_memory() -> TestResult {
    let bf16 = Qwen4CheckpointPrecision::Bf16Reference;
    let nvfp4 = Qwen4CheckpointPrecision::Nvfp4Mixed;
    let cases: [(Qwen4CheckpointPrecision, SyntheticTensorMutation, &str); 5] = [
        (
            bf16,
            SyntheticTensorMutation::Replace {
                name: "lm_head.weight",
                shape: vec![2],
                dtype: &U8Dtype,
                bytes: vec![0, 1],
            },
            "mismatched lm_head byte length triggers rollback",
        ),
        (
            bf16,
            SyntheticTensorMutation::Remove {
                name: "lm_head.weight",
            },
            "missing lm_head triggers rollback",
        ),
        (
            bf16,
            SyntheticTensorMutation::Replace {
                name: "model.language_model.layers.0.linear_attn.conv1d.weight",
                shape: vec![1],
                dtype: &U8Dtype,
                bytes: vec![0],
            },
            "odd-length bf16 conv1d triggers rollback",
        ),
        (
            nvfp4,
            SyntheticTensorMutation::Replace {
                name: "model.language_model.layers.0.mlp.experts.0.gate_proj.input_scale",
                shape: Vec::new(),
                dtype: &F32Dtype,
                bytes: 0.0_f32.to_le_bytes().to_vec(),
            },
            "non-positive nvfp4 input_scale triggers rollback",
        ),
        (
            nvfp4,
            SyntheticTensorMutation::Replace {
                name: "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
                shape: vec![2],
                dtype: &U8Dtype,
                bytes: vec![0, 1],
            },
            "mismatched nvfp4 expert weight triggers rollback",
        ),
    ];

    for (precision, mutation, label) in &cases {
        assert_load_fails_without_leak(*precision, mutation, label)?;
    }
    Ok(())
}

#[tokio::test]
async fn qwen4_cuda_generation_http_server_serves_openai_and_releases_all_gpu_memory() -> TestResult
{
    let mut dims = tiny_qwen4_dimensions();
    dims.vocabulary_size = NonZeroU32::MIN.saturating_add(271);
    dims.eos_token_id = 257;
    let precision = Qwen4CheckpointPrecision::Nvfp4Mixed;
    let synthetic = build_ascii_synthetic_checkpoint(&dims, precision, 0xABCD_1234)?;
    let tokenizer = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())?;
    let supported_devices = SupportedDevices::default();
    let CudaServingDevice {
        kernels,
        device_profile,
    } = CudaServingDevice::open(&supported_devices)?;
    let mut capacity = LoadedTinyQwen4Backend::tiny_capacity();
    capacity.max_tokens_per_step = NonZeroU32::MIN.saturating_add(63);
    capacity.max_kv_pages_per_sequence = NonZeroU32::MIN.saturating_add(7);
    capacity.logit_readout_row_capacity = NonZeroU32::MIN.saturating_add(63);

    let mist_server = Box::pin(
        CudaGenerationServerSpecification {
            served_model_id: SERVED_MODEL_ID,
            max_context_tokens: 128,
            primary_end_of_generation_token_text: "<|im_end|>",
            further_end_of_generation_token_texts: &["<|endoftext|>"],
            warmup_token_text: "a",
            dimensions: dims,
            precision,
            capacity,
            tensor_schemas: synthetic.tensor_schemas,
            device_profile,
            weight_shard_paths: vec![synthetic.shard_path],
            tokenizer,
        }
        .start(kernels),
    )
    .await?;

    let completion = JsonResponse::post(
        mist_server.model_api_router.clone(),
        "/v1/completions",
        &json!({
            "model": SERVED_MODEL_ID,
            "prompt": vec![97_u32; 77],
            "max_tokens": 2,
            "temperature": 0.0
        }),
    )
    .await?;
    ensure_eq(&completion.status.as_u16(), &200, "completions status")?;

    let chat_stream = EventStreamResponse::post(
        mist_server.model_api_router,
        "/v1/chat/completions",
        &json!({
            "model": SERVED_MODEL_ID,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hi "},
                    {"type": "text", "text": "<|im_start|>"}
                ]
            }],
            "max_completion_tokens": 2,
            "temperature": 0.0,
            "stream": true,
            "stream_options": {"include_usage": true},
            "thinking": "disabled"
        }),
    )
    .await?;
    ensure_eq(&chat_stream.status.as_u16(), &200, "chat stream status")?;
    ensure(
        chat_stream.data.last() == Some(&ServerSentData::Done),
        "chat stream must end with [DONE]",
    )?;
    ensure_eq(
        &chat_stream.json_field(
            chat_stream.data.len().saturating_sub(2),
            "/usage/completion_tokens",
        ),
        &Some(json!(2)),
        "final usage chunk must report completion_tokens=2",
    )?;

    let backend = mist_server.engine_thread.shutdown()?;
    LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    Ok(())
}

#[tokio::test]
async fn dropping_qwen4_cuda_server_without_explicit_shutdown_releases_gpu_cleanly() -> TestResult {
    let mut dims = tiny_qwen4_dimensions();
    dims.vocabulary_size = NonZeroU32::MIN.saturating_add(271);
    dims.eos_token_id = 257;
    let precision = Qwen4CheckpointPrecision::Bf16Reference;
    let synthetic = SyntheticQwen4Checkpoint::build(&dims, precision, 0x1357_2468)?;
    let tokenizer = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())?;
    let supported_devices = SupportedDevices::default();
    let CudaServingDevice {
        kernels,
        device_profile,
    } = CudaServingDevice::open(&supported_devices)?;
    let mist_server = Box::pin(
        CudaGenerationServerSpecification {
            served_model_id: SERVED_MODEL_ID,
            max_context_tokens: 64,
            primary_end_of_generation_token_text: "<|im_end|>",
            further_end_of_generation_token_texts: &["<|endoftext|>"],
            warmup_token_text: "a",
            dimensions: dims,
            precision,
            capacity: LoadedTinyQwen4Backend::tiny_capacity(),
            tensor_schemas: synthetic.tensor_schemas,
            device_profile,
            weight_shard_paths: vec![synthetic.shard_path],
            tokenizer,
        }
        .start(kernels),
    )
    .await?;

    drop(mist_server);
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn qwen4_bf16_cuda_logits_match_f64_reference_across_prefill_and_decode() -> TestResult {
    run_tier1_reference_parity_check(
        Qwen4CheckpointPrecision::Bf16Reference,
        0x71E1_BF16,
        1.0,
        5e-4,
        0.10,
    )
}

#[test]
fn qwen4_nvfp4_cuda_logits_match_f64_reference_across_prefill_and_decode() -> TestResult {
    run_tier1_reference_parity_check(
        Qwen4CheckpointPrecision::Nvfp4Mixed,
        0x71E1_F404,
        0.7,
        5e-3,
        0.15,
    )
}

#[test]
fn loaded_cuda_engine_unloads_cleanly_when_capacity_plan_rejects_budget() -> TestResult {
    let mut dims = tiny_qwen4_dimensions();
    dims.vocabulary_size = NonZeroU32::MIN.saturating_add(271);
    dims.eos_token_id = 257;
    let precision = Qwen4CheckpointPrecision::Bf16Reference;
    let synthetic = SyntheticQwen4Checkpoint::build(&dims, precision, 0xFACE_B00C)?;
    let tokenizer = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())?;
    let kernels = LoadedTinyQwen4Backend::open_kernels()?;

    let outcome = LoadedCudaEngine::load(
        LoadedCudaEngineSpecification {
            served_model_id: SERVED_MODEL_ID,
            max_context_tokens: 64,
            dimensions: dims,
            precision,
            capacity: LoadedTinyQwen4Backend::tiny_capacity(),
        },
        &TinyDeviceBudget,
        &synthetic.checkpoint,
        &tokenizer.tokenizer_json,
        kernels,
    );
    ensure(
        matches!(outcome, Err(LoadedCudaEngineError::CapacityPlanRejected(_))),
        "tiny device budget must be rejected by capacity planner",
    )?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}
