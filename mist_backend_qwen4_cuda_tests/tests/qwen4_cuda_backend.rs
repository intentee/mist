use std::borrow::Cow;
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::Debug;
use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::slice;
use std::sync::Arc;
use std::thread;

use serde_json::json;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::mtp_draft_chain_output::MtpDraftChainOutput;
use mist_backend::mtp_draft_chain_sequence::MtpDraftChainSequence;
use mist_backend::mtp_draft_readout::MtpDraftReadout;
use mist_backend::mtp_draft_sequence::MtpDraftSequence;
use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_backend::speculative_verification_commit::SpeculativeVerificationCommit;
use mist_backend::speculative_verify_row::SpeculativeVerifyRow;
use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
use mist_backend_qwen4_cuda::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;
use mist_backend_qwen4_cuda_tests::loaded_tiny_qwen4_backend::LoadedTinyQwen4Backend;
use mist_backend_qwen4_cuda_tests::reference_dimensions_of::reference_dimensions_of;
use mist_backend_qwen4_cuda_tests::synthetic_qwen4_checkpoint::SyntheticQwen4Checkpoint;
use mist_backend_qwen4_cuda_tests::synthetic_tensor_mutation::SyntheticTensorMutation;
use mist_backend_qwen4_cuda_tests::tiny_qwen4_dimensions::tiny_qwen4_dimensions;
use mist_continuous_batching_engine::decision_scheduling_policy::DecisionSchedulingPolicy;
use mist_continuous_batching_engine::generation_event::GenerationEvent;
use mist_continuous_batching_engine::generation_id::GenerationId;
use mist_continuous_batching_engine::generation_request::GenerationRequest;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_continuous_batching_engine::inference_engine_plan::InferenceEnginePlan;
use mist_continuous_batching_engine::log_probability_request::LogProbabilityRequest;
use mist_continuous_batching_engine::output_constraint::OutputConstraint;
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
use mist_qwen4_f64_reference::qwen4_f64_reference_error::Qwen4F64ReferenceError;
use mist_qwen4_f64_reference::qwen4_reference_model::Qwen4ReferenceModel;
use mist_qwen4_f64_reference::reference_mtp_module::ReferenceMtpModule;
use mist_qwen4_f64_reference::reference_weight_format::ReferenceWeightFormat;
use mist_qwen4_fidelity_metrics::fidelity_summary::FidelitySummary;
use mist_qwen4_fidelity_metrics::full_logit_comparison::FullLogitComparison;
use mist_qwen4_fidelity_metrics::token_fidelity_observation::TokenFidelityObservation;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_serving_capacity_plan::embedding_placement::EmbeddingPlacement;
use mist_serving_capacity_plan::weight_compression::WeightCompression;
use mist_supported_devices::supported_devices::SupportedDevices;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
use mist_token_sampler::token_logit::TokenLogit;
use mist_token_sampler::token_sampler::TokenSampler;
use mist_token_sampler::top_k_top_p_spec::TopKTopPSpec;
use mist_token_sampler_greedy::greedy_sampler::GreedySampler;
use mist_token_sampler_top_k_top_p::top_k_top_p_parameters::TopKTopPParameters;
use mist_token_sampler_top_k_top_p::top_k_top_p_sampler::TopKTopPSampler;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

fn assert_invalid_speculative_verify_steps_rejected(backend: &mut Qwen4CudaBackend) -> TestResult {
    let slot0_pages = recurrent_pages_for_group(backend, 0);
    let slot1_pages = recurrent_pages_for_group(backend, 1);
    let make_verify_row = |pos, draft| SpeculativeVerifyRow {
        sampling: RowSamplingMode::Greedy,
        allowed_token_mask: None,
        disallowed_token_ids: Arc::default(),
        sequence_position: pos,
        draft_token_id: draft,
    };
    let mixed_out = backend.run_step(&BackendStep {
        sequences: vec![
            ScheduledSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![0],
                    recurrent_state_pages: slot0_pages.clone(),
                },
                first_new_token_position: 0,
                new_token_ids: vec![1, 2],
                readout: SequenceReadout::EveryNewTokenSpeculativeVerify {
                    rows: vec![make_verify_row(1, Some(2)), make_verify_row(2, None)],
                },
                recurrent_state_source: RecurrentStateSource::Zeroed,
                recurrent_state_snapshot_saves: Vec::new(),
            },
            ScheduledSequence {
                sequence_slot: 1,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![1],
                    recurrent_state_pages: slot1_pages,
                },
                first_new_token_position: 0,
                new_token_ids: vec![1],
                readout: SequenceReadout::LastNewTokenLogits,
                recurrent_state_source: RecurrentStateSource::Zeroed,
                recurrent_state_snapshot_saves: Vec::new(),
            },
        ],
    })?;
    ensure(
        matches!(
            mixed_out.sequences.as_slice(),
            [seq0, seq1] if seq0.sampled_token_logits.len() == 2 && seq1.vectors.len() == 1
        ),
        "mixing speculative verify with FullLogits must split into clean sub-rounds",
    )?;
    backend.commit_speculative_verification(&[SpeculativeVerificationCommit {
        sequence_slot: 0,
        confirmed_token_count: 1,
    }])?;
    ensure(
        matches!(
            backend.run_step(&BackendStep {
                sequences: vec![ScheduledSequence {
                    sequence_slot: 0,
                    pages_source: SequencePagesSource::Assigned {
                        kv_pages: vec![0],
                        recurrent_state_pages: slot0_pages,
                    },
                    first_new_token_position: 0,
                    new_token_ids: vec![1, 2, 3, 4, 5],
                    readout: SequenceReadout::EveryNewTokenSpeculativeVerify {
                        rows: vec![
                            make_verify_row(1, Some(2)),
                            make_verify_row(2, Some(3)),
                            make_verify_row(3, Some(4)),
                            make_verify_row(4, Some(5)),
                            make_verify_row(5, None),
                        ],
                    },
                    recurrent_state_source: RecurrentStateSource::Zeroed,
                    recurrent_state_snapshot_saves: Vec::new(),
                }],
            }),
            Err(Qwen4CudaBackendError::InvalidStep { .. })
        ),
        "speculative verify with more than 4 tokens per slot must fail",
    )
}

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

fn new_prefill_sequence(
    slot_pages: &[Vec<u32>],
    slot: u32,
    tokens: Vec<u32>,
    readout: SequenceReadout,
) -> ScheduledSequence {
    ScheduledSequence {
        sequence_slot: slot,
        pages_source: SequencePagesSource::Assigned {
            kv_pages: vec![slot],
            recurrent_state_pages: slot_pages.get(slot as usize).cloned().unwrap_or_default(),
        },
        first_new_token_position: 0,
        new_token_ids: tokens,
        readout,
        recurrent_state_source: RecurrentStateSource::Zeroed,
        recurrent_state_snapshot_saves: Vec::new(),
    }
}

fn recurrent_pages_for_group(backend: &Qwen4CudaBackend, group_index: u32) -> Vec<u32> {
    let count = u32::try_from(backend.profile().kv_pages_per_recurrent_state).unwrap_or(0);
    let base = 16_u32.saturating_add(group_index.saturating_mul(count));
    (0..count)
        .map(|offset| base.saturating_add(offset))
        .collect()
}

fn scheduled_filtered_sequence(
    backend: &Qwen4CudaBackend,
    sequence_slot: u32,
    kv_page: u32,
    readout: SequenceReadout,
) -> ScheduledSequence {
    ScheduledSequence {
        sequence_slot,
        pages_source: SequencePagesSource::Assigned {
            kv_pages: vec![kv_page],
            recurrent_state_pages: recurrent_pages_for_group(backend, sequence_slot),
        },
        first_new_token_position: 0,
        new_token_ids: vec![1, 2],
        readout,
        recurrent_state_source: RecurrentStateSource::Zeroed,
        recurrent_state_snapshot_saves: Vec::new(),
    }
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
        Qwen4CheckpointPrecision::Bf16Reference => ReferenceWeightFormat::Bf16,
        Qwen4CheckpointPrecision::Nvfp4Mixed => ReferenceWeightFormat::Nvfp4RoutedExperts,
    };
    let reference_model = Qwen4ReferenceModel::load(
        &synthetic.checkpoint,
        reference_dimensions_of(&dims),
        reference_precision,
    )?;

    let tokens: [u32; 10] = [1, 7, 13, 2, 19, 5, 11, 3, 23, 8];
    let reference_logits = reference_model.forward_sequence_logits(&tokens)?;
    let mut loaded = LoadedTinyQwen4Backend::load(precision, seed)?;
    let mut observations: Vec<TokenFidelityObservation> = Vec::with_capacity(tokens.len());

    let slot0_pages = recurrent_pages_for_group(&loaded.backend, 0);
    let prefill_out = loaded.backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0, 1],
                recurrent_state_pages: slot0_pages,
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
    let snap1_pages = recurrent_pages_for_group(backend, 5);
    let slot2_pages = recurrent_pages_for_group(backend, 2);
    let continued = backend.run_step(&BackendStep {
        sequences: vec![
            ScheduledSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Resident,
                first_new_token_position: 20,
                new_token_ids: vec![4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56],
                readout: SequenceReadout::EveryNewTokenLogits,
                recurrent_state_source: RecurrentStateSource::Resident,
                recurrent_state_snapshot_saves: Vec::new(),
            },
            ScheduledSequence {
                sequence_slot: 1,
                pages_source: SequencePagesSource::Resident,
                first_new_token_position: 20,
                new_token_ids: vec![4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48],
                readout: SequenceReadout::Nothing,
                recurrent_state_source: RecurrentStateSource::Resident,
                recurrent_state_snapshot_saves: vec![RecurrentStateSnapshotSave {
                    token_count: 32,
                    snapshot_kv_pages: snap1_pages.clone(),
                }],
            },
        ],
    })?;
    let continued_seq = continued
        .sequences
        .first()
        .ok_or("missing continued sequence")?;
    ensure_eq(&continued_seq.vectors.len(), &14, "continued vectors")?;

    let unaligned_snapshot = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Resident,
            first_new_token_position: 34,
            new_token_ids: vec![5, 6],
            readout: SequenceReadout::Nothing,
            recurrent_state_source: RecurrentStateSource::Resident,
            recurrent_state_snapshot_saves: vec![RecurrentStateSnapshotSave {
                token_count: 35,
                snapshot_kv_pages: snap1_pages.clone(),
            }],
        }],
    });
    ensure(
        unaligned_snapshot.is_err(),
        "non-chunk-aligned snapshot save must be rejected",
    )?;

    let mixed_decode = backend.run_step(&BackendStep {
        sequences: vec![
            ScheduledSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Resident,
                first_new_token_position: 34,
                new_token_ids: vec![5],
                readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
                recurrent_state_source: RecurrentStateSource::Resident,
                recurrent_state_snapshot_saves: Vec::new(),
            },
            ScheduledSequence {
                sequence_slot: 2,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![0, 1, 3],
                    recurrent_state_pages: slot2_pages,
                },
                first_new_token_position: 32,
                new_token_ids: vec![6],
                readout: SequenceReadout::LastNewTokenLogits,
                recurrent_state_source: RecurrentStateSource::Snapshot {
                    snapshot_kv_pages: snap1_pages,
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
            first_new_token_position: 35,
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

    let argmax_replay = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Resident,
            first_new_token_position: 36,
            new_token_ids: vec![10],
            readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
            recurrent_state_source: RecurrentStateSource::Resident,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    let replay_hit = argmax_replay
        .sequences
        .first()
        .and_then(
            |SequenceReadoutOutput {
                 highest_vocabulary_logits,
                 ..
             }| highest_vocabulary_logits.first(),
        )
        .ok_or("missing replayed argmax readout")?;
    ensure(
        matches!(replay_hit, HighestLogit::Finite(_)),
        "replayed argmax readout must be finite",
    )?;

    let large_prefill = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 3,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![4],
                recurrent_state_pages: recurrent_pages_for_group(backend, 3),
            },
            first_new_token_position: 0,
            new_token_ids: (1..=16).collect(),
            readout: SequenceReadout::LastNewTokenLogits,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    let large_prefill_logits = large_prefill
        .sequences
        .first()
        .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
        .ok_or("missing large prefill logits")?;
    ensure(
        large_prefill_logits.iter().all(|logit| logit.is_finite()),
        "large prefill logits must be finite",
    )?;

    let nothing_step = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Resident,
            first_new_token_position: 37,
            new_token_ids: vec![11],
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

fn step_engine_until_ended(
    engine: &mut InferenceEngine<Qwen4CudaBackend, LlguidanceTokenConstraint>,
    ids: &[GenerationId],
    collected: &mut [Vec<u32>],
    ended: &mut usize,
    target_ended: usize,
) -> TestResult {
    while *ended < target_ended {
        for event in engine.step()?.generation_events {
            match event {
                GenerationEvent::TokenGenerated {
                    generation_id,
                    output_token,
                } => {
                    if let Some(pos) = ids.iter().position(|&id| id == generation_id)
                        && let Some(target) = collected.get_mut(pos)
                    {
                        target.push(output_token.generated_token.token_id);
                    }
                }
                GenerationEvent::Ended { .. } => {
                    *ended = ended.saturating_add(1);
                }
            }
        }
    }
    Ok(())
}

fn run_synthetic_engine_generation(
    SyntheticQwen4Checkpoint { checkpoint, .. }: &SyntheticQwen4Checkpoint,
    precision: Qwen4CheckpointPrecision,
    max_speculative_draft_tokens: u32,
    prompts: &[Vec<u32>],
    max_generated: usize,
    sampler_factory: impl Fn() -> Box<dyn TokenSampler + Send>,
) -> Result<Vec<Vec<u32>>, Box<dyn Error>> {
    let dims = tiny_qwen4_dimensions();
    let capacity = LoadedTinyQwen4Backend::tiny_capacity();
    let vocab = Arc::new(AllowedTokenIdSet::every_token_id_below(
        dims.vocabulary_size,
    ));
    let backend = Qwen4CudaBackend::load(
        LoadedTinyQwen4Backend::open_kernels()?,
        checkpoint,
        dims,
        precision,
        capacity,
        vocab,
    )?
    .with_max_speculative_draft_tokens(max_speculative_draft_tokens);
    let profile = backend.profile();
    let memory_budget = profile
        .memory_footprint
        .weights_and_workspace_bytes
        .saturating_add(profile.memory_footprint.graph_pool_bytes)
        .saturating_add(
            profile
                .memory_footprint
                .bytes_per_kv_page
                .get()
                .saturating_mul(u64::from(capacity.kv_page_count.get())),
        )
        .saturating_add(
            profile
                .memory_footprint
                .bytes_per_recurrent_state_slot
                .saturating_mul(profile.memory_footprint.recurrent_state_slot_count),
        );
    let plan_budget = CapacityPlan::new(
        SERVED_MODEL_ID,
        64,
        memory_budget,
        profile.memory_footprint.host_pinned_memory_bytes,
        &profile,
    )?;
    let engine_plan = InferenceEnginePlan::new::<Qwen4CudaBackendError>(&plan_budget, &profile)?;
    let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(backend, &engine_plan)?;
    let mut ids: Vec<GenerationId> = Vec::with_capacity(prompts.len());
    let mut collected: Vec<Vec<u32>> = vec![Vec::new(); prompts.len()];
    let mut ended = 0_usize;

    for (idx, prompt) in prompts.iter().enumerate() {
        let gen_id = engine.submit_generation(GenerationRequest {
            prompt_token_ids: prompt.clone(),
            max_generated_token_count: NonZeroUsize::new(max_generated)
                .unwrap_or(NonZeroUsize::MIN),
            stop_token_ids: BTreeSet::new(),
            disallowed_token_ids: Arc::default(),
            single_use_token_ids: BTreeSet::new(),
            sampler: sampler_factory(),
            output_constraint: OutputConstraint::Unconstrained,
            log_probability_request: LogProbabilityRequest::Omitted,
            explicit_snapshot_prefix_token_counts: Vec::new(),
        })??;
        ids.push(gen_id);
        if idx == 0 {
            step_engine_until_ended(&mut engine, &ids, &mut collected, &mut ended, 1)?;
        }
    }
    step_engine_until_ended(&mut engine, &ids, &mut collected, &mut ended, prompts.len())?;

    LoadedTinyQwen4Backend::close_kernels(engine.into_backend().unload()?)?;
    Ok(collected)
}

fn argmax_f64_row(row: &[f64]) -> Result<u32, Box<dyn Error>> {
    row.iter()
        .enumerate()
        .max_by(|&(_, left), &(_, right)| left.total_cmp(right))
        .and_then(|(idx, _)| u32::try_from(idx).ok())
        .ok_or_else(|| "empty reference logit row".into())
}

fn run_cuda_mtp_draft_token(
    backend: &mut Qwen4CudaBackend,
    first_mtp_position: u32,
    token_id: u32,
    commits_mtp_state: bool,
    reset_speculative_tail_from_committed: bool,
) -> Result<u32, Box<dyn Error>> {
    let out = backend.run_mtp_draft_step(&[MtpDraftSequence {
        sequence_slot: 0,
        pages_source: SequencePagesSource::Resident,
        first_mtp_position,
        token_ids: vec![token_id],
        commits_mtp_state,
        reset_speculative_tail_from_committed,
        draft_readout: Some(MtpDraftReadout {
            allowed_token_mask: None,
            disallowed_token_ids: Arc::default(),
        }),
    }])?;
    match out.first().copied().flatten() {
        Some(SampledTokenLogit::Sampled(TokenLogit { token_id, .. })) => Ok(token_id),
        other => Err(format!("unexpected cuda MTP draft output: {other:?}").into()),
    }
}

fn reference_followup_logits_for_cases(
    backend: &mut Qwen4CudaBackend,
    all_tokens: &[u32],
    cases: &[ChunkBoundaryVerifyCase],
) -> Result<Vec<Vec<f64>>, Box<dyn Error>> {
    let slot0_pages = recurrent_pages_for_group(backend, 0);
    let mut expected_followups = Vec::with_capacity(cases.len());
    for &ChunkBoundaryVerifyCase {
        first_row,
        accepted,
    } in cases
    {
        let warmup_prefix = all_tokens
            .get(..(first_row as usize))
            .ok_or("missing prefix")?
            .to_vec();
        backend.run_step(&BackendStep {
            sequences: vec![ScheduledSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![0, 1],
                    recurrent_state_pages: slot0_pages.clone(),
                },
                first_new_token_position: 0,
                new_token_ids: warmup_prefix,
                readout: SequenceReadout::Nothing,
                recurrent_state_source: RecurrentStateSource::Zeroed,
                recurrent_state_snapshot_saves: Vec::new(),
            }],
        })?;
        for step in 0..accepted {
            let pos = first_row.saturating_add(step);
            let tok = all_tokens.get(pos as usize).copied().ok_or("missing tok")?;
            backend.run_step(&BackendStep {
                sequences: vec![ScheduledSequence {
                    sequence_slot: 0,
                    pages_source: SequencePagesSource::Resident,
                    first_new_token_position: pos,
                    new_token_ids: vec![tok],
                    readout: SequenceReadout::Nothing,
                    recurrent_state_source: RecurrentStateSource::Resident,
                    recurrent_state_snapshot_saves: Vec::new(),
                }],
            })?;
        }
        let followup_pos = first_row.saturating_add(accepted);
        let followup_tok = all_tokens
            .get(followup_pos as usize)
            .copied()
            .ok_or("missing tok")?;
        let out = backend.run_step(&BackendStep {
            sequences: vec![ScheduledSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Resident,
                first_new_token_position: followup_pos,
                new_token_ids: vec![followup_tok],
                readout: SequenceReadout::LastNewTokenLogits,
                recurrent_state_source: RecurrentStateSource::Resident,
                recurrent_state_snapshot_saves: Vec::new(),
            }],
        })?;
        expected_followups.push(
            out.sequences
                .first()
                .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
                .cloned()
                .ok_or("missing reference followup logits")?,
        );
    }
    Ok(expected_followups)
}

fn warmup_slots_for_chunk_boundary_cases(
    backend: &mut Qwen4CudaBackend,
    all_tokens: &[u32],
    cases: &[ChunkBoundaryVerifyCase],
) -> TestResult {
    for (slot_idx, &ChunkBoundaryVerifyCase { first_row, .. }) in cases.iter().enumerate() {
        let slot = u32::try_from(slot_idx)?;
        let kv_base = slot.saturating_mul(2);
        let slot_pages = recurrent_pages_for_group(backend, slot);
        let prefix = all_tokens
            .get(..(first_row as usize))
            .ok_or("missing warmup prefix")?
            .to_vec();
        backend.run_step(&BackendStep {
            sequences: vec![ScheduledSequence {
                sequence_slot: slot,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![kv_base, kv_base.saturating_add(1)],
                    recurrent_state_pages: slot_pages,
                },
                first_new_token_position: 0,
                new_token_ids: prefix,
                readout: SequenceReadout::Nothing,
                recurrent_state_source: RecurrentStateSource::Zeroed,
                recurrent_state_snapshot_saves: Vec::new(),
            }],
        })?;
    }
    Ok(())
}

fn assert_chunk_boundary_followups(
    backend: &mut Qwen4CudaBackend,
    precision: Qwen4CheckpointPrecision,
    all_tokens: &[u32],
    cases: &[ChunkBoundaryVerifyCase],
    expected_followups: &[Vec<f64>],
) -> TestResult {
    for (
        (
            slot_idx,
            &ChunkBoundaryVerifyCase {
                first_row,
                accepted,
            },
        ),
        expected,
    ) in cases.iter().enumerate().zip(expected_followups)
    {
        let pos = first_row.saturating_add(accepted);
        let tok = all_tokens.get(pos as usize).copied().ok_or("missing tok")?;
        let actual = backend.run_step(&BackendStep {
            sequences: vec![ScheduledSequence {
                sequence_slot: u32::try_from(slot_idx)?,
                pages_source: SequencePagesSource::Resident,
                first_new_token_position: pos,
                new_token_ids: vec![tok],
                readout: SequenceReadout::LastNewTokenLogits,
                recurrent_state_source: RecurrentStateSource::Resident,
                recurrent_state_snapshot_saves: Vec::new(),
            }],
        })?;
        let actual_logits = actual
            .sequences
            .first()
            .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
            .ok_or("missing actual followup logits")?;
        ensure_eq(
            actual_logits,
            expected,
            &format!(
                "chunk-crossing verify commit must match unbatched logits bit-for-bit ({precision:?}, first_row={first_row}, accepted={accepted})"
            ),
        )?;
    }
    Ok(())
}

fn run_chunk_boundary_verify_precision(
    precision: Qwen4CheckpointPrecision,
    seed: u64,
) -> TestResult {
    let make_verify_row = |pos, draft| SpeculativeVerifyRow {
        sampling: RowSamplingMode::Greedy,
        allowed_token_mask: None,
        disallowed_token_ids: Arc::default(),
        sequence_position: pos,
        draft_token_id: draft,
    };
    let cases = [
        ChunkBoundaryVerifyCase {
            first_row: 12,
            accepted: 1,
        },
        ChunkBoundaryVerifyCase {
            first_row: 13,
            accepted: 3,
        },
        ChunkBoundaryVerifyCase {
            first_row: 14,
            accepted: 3,
        },
        ChunkBoundaryVerifyCase {
            first_row: 15,
            accepted: 4,
        },
    ];
    let LoadedTinyQwen4Backend {
        synthetic: _synth,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load(precision, seed)?;

    let all_tokens: Vec<u32> = (1_u32..=24).collect();
    let expected_followups =
        reference_followup_logits_for_cases(&mut backend, &all_tokens, &cases)?;
    warmup_slots_for_chunk_boundary_cases(&mut backend, &all_tokens, &cases)?;

    let verify_sequences: Vec<ScheduledSequence> = cases
        .iter()
        .enumerate()
        .map(|(slot_idx, &ChunkBoundaryVerifyCase { first_row, .. })| {
            let start = first_row as usize;
            let toks = all_tokens
                .get(start..start.saturating_add(4))
                .unwrap_or_default()
                .to_vec();
            let rows = vec![
                make_verify_row(first_row.saturating_add(1), toks.get(1).copied()),
                make_verify_row(first_row.saturating_add(2), toks.get(2).copied()),
                make_verify_row(first_row.saturating_add(3), toks.get(3).copied()),
                make_verify_row(first_row.saturating_add(4), None),
            ];
            ScheduledSequence {
                sequence_slot: u32::try_from(slot_idx).unwrap_or(0),
                pages_source: SequencePagesSource::Resident,
                first_new_token_position: first_row,
                new_token_ids: toks,
                readout: SequenceReadout::EveryNewTokenSpeculativeVerify { rows },
                recurrent_state_source: RecurrentStateSource::Resident,
                recurrent_state_snapshot_saves: Vec::new(),
            }
        })
        .collect();
    let verify_out = backend.run_step(&BackendStep {
        sequences: verify_sequences,
    })?;
    ensure_eq(&verify_out.sequences.len(), &4, "4 verify sequences")?;

    let commits: Vec<SpeculativeVerificationCommit> = cases
        .iter()
        .enumerate()
        .map(|(slot_idx, &ChunkBoundaryVerifyCase { accepted, .. })| {
            SpeculativeVerificationCommit {
                sequence_slot: u32::try_from(slot_idx).unwrap_or(0),
                confirmed_token_count: accepted,
            }
        })
        .collect();
    backend.commit_speculative_verification(&commits)?;
    assert_chunk_boundary_followups(
        &mut backend,
        precision,
        &all_tokens,
        &cases,
        &expected_followups,
    )?;

    LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    Ok(())
}

fn warm_three_slots_for_mtp_chain(
    backend: &mut Qwen4CudaBackend,
    prompts: [&[u32]; 3],
    verify_counts: [usize; 3],
) -> TestResult {
    let rec_per_slot = backend.profile().kv_pages_per_recurrent_state;
    let base_kv = u32::try_from(rec_per_slot.saturating_mul(4))?;
    let mut seqs = Vec::with_capacity(3);
    for (slot_idx, prompt) in prompts.iter().enumerate() {
        let slot_u32 = u32::try_from(slot_idx)?;
        seqs.push(ScheduledSequence {
            sequence_slot: slot_u32,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![base_kv.saturating_add(slot_u32)],
                recurrent_state_pages: recurrent_pages_for_group(backend, slot_u32),
            },
            first_new_token_position: 0,
            new_token_ids: prompt.to_vec(),
            readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        });
    }
    drop(backend.run_step(&BackendStep { sequences: seqs })?);

    if verify_counts.iter().any(|&count| count > 1) {
        let make_row = |pos, draft| SpeculativeVerifyRow {
            sampling: RowSamplingMode::Greedy,
            allowed_token_mask: None,
            disallowed_token_ids: Arc::default(),
            sequence_position: pos,
            draft_token_id: draft,
        };
        let mut verify_seqs = Vec::with_capacity(3);
        let mut commits = Vec::with_capacity(3);
        for (slot_idx, (&prompt, &count)) in prompts.iter().zip(&verify_counts).enumerate() {
            let slot_u32 = u32::try_from(slot_idx)?;
            let pos = u32::try_from(prompt.len())?;
            let toks: Vec<u32> = (0..count)
                .map(|offset| {
                    u32::try_from(
                        offset
                            .saturating_add(slot_idx)
                            .saturating_add(2)
                            .checked_rem(15)
                            .unwrap_or(0)
                            .saturating_add(1),
                    )
                    .unwrap_or(1)
                })
                .collect();
            let rows: Vec<SpeculativeVerifyRow> = (0..count)
                .map(|idx| {
                    make_row(
                        pos.saturating_add(u32::try_from(idx.saturating_add(1)).unwrap_or(1)),
                        toks.get(idx.saturating_add(1)).copied(),
                    )
                })
                .collect();
            verify_seqs.push(ScheduledSequence {
                sequence_slot: slot_u32,
                pages_source: SequencePagesSource::Resident,
                first_new_token_position: pos,
                new_token_ids: toks,
                readout: SequenceReadout::EveryNewTokenSpeculativeVerify { rows },
                recurrent_state_source: RecurrentStateSource::Resident,
                recurrent_state_snapshot_saves: Vec::new(),
            });
            commits.push(SpeculativeVerificationCommit {
                sequence_slot: slot_u32,
                confirmed_token_count: u32::try_from(count)?,
            });
        }
        drop(backend.run_step(&BackendStep {
            sequences: verify_seqs,
        })?);
        backend.commit_speculative_verification(&commits)?;
    }
    Ok(())
}

fn step_by_step_mtp_chain_reference(
    backend: &mut Qwen4CudaBackend,
    d1_requests: &[MtpDraftSequence],
    single_use: [Option<u32>; 3],
    chain_depth: usize,
) -> Result<Vec<Vec<Option<SampledTokenLogit>>>, Box<dyn Error>> {
    let mut per_seq: Vec<Vec<Option<SampledTokenLogit>>> =
        vec![Vec::with_capacity(chain_depth); d1_requests.len()];
    let mut disallowed: Vec<BTreeSet<u32>> = d1_requests
        .iter()
        .map(|MtpDraftSequence { draft_readout, .. }| {
            draft_readout.as_ref().map_or_else(
                BTreeSet::new,
                |MtpDraftReadout {
                     disallowed_token_ids,
                     ..
                 }| (**disallowed_token_ids).clone(),
            )
        })
        .collect();
    let d1_out = backend.run_mtp_draft_step(d1_requests)?;
    let mut last_toks = Vec::with_capacity(d1_requests.len());
    for (idx, out) in d1_out.into_iter().enumerate() {
        per_seq.get_mut(idx).ok_or("missing seq")?.push(out);
        let tok = match out {
            Some(SampledTokenLogit::Sampled(token_logit)) => token_logit.token_id,
            _ => 0,
        };
        if single_use.get(idx).copied().flatten() == Some(tok)
            && let Some(set) = disallowed.get_mut(idx)
        {
            set.insert(tok);
        }
        last_toks.push(tok);
    }

    for depth in 2..=chain_depth {
        let pos_offset = u32::try_from(depth.saturating_sub(2))?;
        let reqs: Vec<MtpDraftSequence> = d1_requests
            .iter()
            .enumerate()
            .map(
                |(
                    idx,
                    MtpDraftSequence {
                        sequence_slot,
                        first_mtp_position,
                        token_ids,
                        ..
                    },
                )| MtpDraftSequence {
                    sequence_slot: *sequence_slot,
                    pages_source: SequencePagesSource::Resident,
                    first_mtp_position: first_mtp_position
                        .saturating_add(u32::try_from(token_ids.len()).unwrap_or(1))
                        .saturating_add(pos_offset),
                    token_ids: vec![last_toks.get(idx).copied().unwrap_or(0)],
                    commits_mtp_state: false,
                    reset_speculative_tail_from_committed: depth == 2,
                    draft_readout: Some(MtpDraftReadout {
                        allowed_token_mask: None,
                        disallowed_token_ids: Arc::new(
                            disallowed.get(idx).cloned().unwrap_or_default(),
                        ),
                    }),
                },
            )
            .collect();
        let step_out = backend.run_mtp_draft_step(&reqs)?;
        for (idx, out) in step_out.into_iter().enumerate() {
            per_seq.get_mut(idx).ok_or("missing seq")?.push(out);
            let tok = match out {
                Some(SampledTokenLogit::Sampled(token_logit)) => token_logit.token_id,
                _ => 0,
            };
            if single_use.get(idx).copied().flatten() == Some(tok)
                && let Some(set) = disallowed.get_mut(idx)
            {
                set.insert(tok);
            }
            if let Some(slot) = last_toks.get_mut(idx) {
                *slot = tok;
            }
        }
    }
    Ok(per_seq)
}

fn verify_gpu_mtp_chain_case(
    backend: &mut Qwen4CudaBackend,
    prompts: [&[u32]; 3],
    verify_counts: [usize; 3],
    disallowed_per_seq: [&[u32]; 3],
    force_single_use_on_seq0_d1: bool,
) -> TestResult {
    let rec_per_slot = backend.profile().kv_pages_per_recurrent_state;
    let base_kv = u32::try_from(rec_per_slot.saturating_mul(4)).unwrap_or(0);
    let rec_pages: [Vec<u32>; 3] = [
        recurrent_pages_for_group(backend, 0),
        recurrent_pages_for_group(backend, 1),
        recurrent_pages_for_group(backend, 2),
    ];
    let build_d1 = |use_assigned: bool| -> Vec<MtpDraftSequence> {
        prompts
            .iter()
            .zip(verify_counts)
            .zip(disallowed_per_seq)
            .enumerate()
            .map(|(slot_idx, ((prompt, count), dis))| {
                let slot_u32 = u32::try_from(slot_idx).unwrap_or(0);
                let first_pos = u32::try_from(prompt.len().saturating_sub(1)).unwrap_or(0);
                let toks: Vec<u32> = (0..count)
                    .map(|off| {
                        u32::try_from(
                            off.saturating_add(slot_idx)
                                .saturating_add(3)
                                .checked_rem(15)
                                .unwrap_or(0)
                                .saturating_add(1),
                        )
                        .unwrap_or(1)
                    })
                    .collect();
                MtpDraftSequence {
                    sequence_slot: slot_u32,
                    pages_source: if use_assigned {
                        SequencePagesSource::Assigned {
                            kv_pages: vec![base_kv.saturating_add(slot_u32)],
                            recurrent_state_pages: rec_pages
                                .get(slot_idx)
                                .cloned()
                                .unwrap_or_default(),
                        }
                    } else {
                        SequencePagesSource::Resident
                    },
                    first_mtp_position: first_pos,
                    token_ids: toks,
                    commits_mtp_state: true,
                    reset_speculative_tail_from_committed: false,
                    draft_readout: Some(MtpDraftReadout {
                        allowed_token_mask: None,
                        disallowed_token_ids: Arc::new(dis.iter().copied().collect()),
                    }),
                }
            })
            .collect()
    };

    warm_three_slots_for_mtp_chain(backend, prompts, verify_counts)?;
    let d1_probe = build_d1(false);
    let probe_out = backend.run_mtp_draft_step(&d1_probe)?;
    let seq0_d1_tok = match probe_out.first().copied().flatten() {
        Some(SampledTokenLogit::Sampled(token_logit)) => Some(token_logit.token_id),
        _ => None,
    };
    let single_use = [
        force_single_use_on_seq0_d1.then_some(seq0_d1_tok).flatten(),
        None,
        None,
    ];

    warm_three_slots_for_mtp_chain(backend, prompts, verify_counts)?;
    let d1_ref = build_d1(false);
    let expected = step_by_step_mtp_chain_reference(backend, &d1_ref, single_use, 3)?;

    warm_three_slots_for_mtp_chain(backend, prompts, verify_counts)?;
    let d1_chain: Vec<MtpDraftChainSequence> = build_d1(true)
        .into_iter()
        .zip(single_use)
        .map(
            |(initial_step, single_use_token_id)| MtpDraftChainSequence {
                initial_step,
                single_use_token_id,
            },
        )
        .collect();
    let three = NonZeroU32::new(3).ok_or("non-zero")?;
    let MtpDraftChainOutput {
        per_sequence_drafts: actual,
    } = backend
        .run_mtp_draft_chain(&d1_chain, three)?
        .ok_or("eligible GPU MTP chain must return Some")?;
    ensure_eq(
        &actual,
        &expected,
        "GPU-chained MTP d1->d2->d3 outputs must match step-by-step bit-for-bit",
    )
}

fn run_gpu_mtp_chain_precision(precision: Qwen4CheckpointPrecision, seed: u64) -> TestResult {
    let LoadedTinyQwen4Backend {
        synthetic: _synth,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load(precision, seed)?;

    let two = NonZeroU32::new(2).ok_or("non-zero")?;
    let sixteen = NonZeroU32::new(16).ok_or("non-zero")?;
    ensure_eq(
        &backend.run_mtp_draft_chain(&[], two)?,
        &None,
        "empty chain",
    )?;
    let base_seq = MtpDraftChainSequence {
        initial_step: MtpDraftSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Resident,
            first_mtp_position: 0,
            token_ids: vec![1],
            commits_mtp_state: true,
            reset_speculative_tail_from_committed: false,
            draft_readout: Some(MtpDraftReadout {
                allowed_token_mask: None,
                disallowed_token_ids: Arc::default(),
            }),
        },
        single_use_token_id: None,
    };
    ensure_eq(
        &backend.run_mtp_draft_chain(slice::from_ref(&base_seq), NonZeroU32::MIN)?,
        &None,
        "depth 1 ineligible",
    )?;
    let oversized: Vec<MtpDraftChainSequence> = (0..12).map(|_| base_seq.clone()).collect();
    ensure_eq(
        &backend.run_mtp_draft_chain(&oversized, two)?,
        &None,
        "batch above max slots ineligible",
    )?;
    let masked = MtpDraftChainSequence {
        initial_step: MtpDraftSequence {
            draft_readout: Some(MtpDraftReadout {
                allowed_token_mask: Some(Arc::new(AllowedTokenIdSet::every_token_id_below(
                    sixteen,
                ))),
                disallowed_token_ids: Arc::default(),
            }),
            ..base_seq.initial_step
        },
        single_use_token_id: None,
    };
    ensure_eq(
        &backend.run_mtp_draft_chain(&[masked], two)?,
        &None,
        "constrained mask ineligible",
    )?;

    let prompts: [&[u32]; 3] = [&[1, 2, 3], &[4, 5, 6, 7], &[2, 4, 6, 8, 10]];
    verify_gpu_mtp_chain_case(&mut backend, prompts, [1, 1, 1], [&[0], &[], &[1, 2]], true)?;
    verify_gpu_mtp_chain_case(&mut backend, prompts, [1, 3, 2], [&[], &[3], &[4]], true)?;
    verify_gpu_mtp_chain_case(&mut backend, prompts, [2, 1, 3], [&[5], &[], &[]], false)?;

    LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    Ok(())
}

fn assert_selected_logits_match_reference(
    selected: &[TokenLogit],
    reference_row: &[f64],
    label: &str,
) -> TestResult {
    for &TokenLogit { token_id, logit } in selected {
        let reference = *reference_row
            .get(token_id as usize)
            .ok_or("token_id out of reference bounds")?;
        ensure((logit - reference).abs() <= 1e-4, label)?;
    }
    Ok(())
}

fn assert_invalid_selected_logit_steps_rejected(
    backend: &mut Qwen4CudaBackend,
    slot0_pages: &[u32],
) -> TestResult {
    for (token_ids, message) in [
        (
            Arc::from([] as [u32; 0]),
            "empty selected logit list must be rejected",
        ),
        (
            Arc::from([99_999_u32]),
            "out-of-vocabulary selected logit token_id must be rejected",
        ),
    ] {
        ensure(
            matches!(
                backend.run_step(&BackendStep {
                    sequences: vec![ScheduledSequence {
                        sequence_slot: 0,
                        pages_source: SequencePagesSource::Assigned {
                            kv_pages: vec![0],
                            recurrent_state_pages: slot0_pages.to_vec(),
                        },
                        first_new_token_position: 0,
                        new_token_ids: vec![1],
                        readout: SequenceReadout::LastNewTokenSelectedLogits { token_ids },
                        recurrent_state_source: RecurrentStateSource::Zeroed,
                        recurrent_state_snapshot_saves: Vec::new(),
                    }],
                }),
                Err(Qwen4CudaBackendError::InvalidStep { .. })
            ),
            message,
        )?;
    }
    Ok(())
}

fn scheduled_zeroed_sequence(
    sequence_slot: u32,
    kv_page: u32,
    recurrent_state_pages: Vec<u32>,
    new_token_ids: Vec<u32>,
    readout: SequenceReadout,
) -> ScheduledSequence {
    ScheduledSequence {
        sequence_slot,
        pages_source: SequencePagesSource::Assigned {
            kv_pages: vec![kv_page],
            recurrent_state_pages,
        },
        first_new_token_position: 0,
        new_token_ids,
        readout,
        recurrent_state_source: RecurrentStateSource::Zeroed,
        recurrent_state_snapshot_saves: Vec::new(),
    }
}

fn assert_identity_selected_readout_matches_reference(
    backend: &mut Qwen4CudaBackend,
    slot0_pages: &[u32],
    subset: &Arc<[u32]>,
) -> TestResult {
    let full_single = backend.run_step(&BackendStep {
        sequences: vec![scheduled_zeroed_sequence(
            0,
            0,
            slot0_pages.to_vec(),
            vec![1_u32],
            SequenceReadout::LastNewTokenLogits,
        )],
    })?;
    let full_single_row = full_single
        .sequences
        .first()
        .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
        .ok_or("missing full logits for single-token identity readout")?;
    let selected_single = backend.run_step(&BackendStep {
        sequences: vec![scheduled_zeroed_sequence(
            0,
            0,
            slot0_pages.to_vec(),
            vec![1_u32],
            SequenceReadout::LastNewTokenSelectedLogits {
                token_ids: Arc::clone(subset),
            },
        )],
    })?;
    let selected_single_row = selected_single
        .sequences
        .first()
        .and_then(
            |SequenceReadoutOutput {
                 selected_token_logit_rows,
                 ..
             }| selected_token_logit_rows.first(),
        )
        .ok_or("missing selected logits for single-token identity readout")?;
    assert_selected_logits_match_reference(
        selected_single_row,
        full_single_row,
        "identity selected logit readout diverges from full logits",
    )
}

fn assert_mixed_selected_round_matches_reference(
    backend: &mut Qwen4CudaBackend,
    [slot0_pages, slot1_pages, slot2_pages]: [&[u32]; 3],
    [prompt_a, prompt_b]: [&[u32]; 2],
    [subset_a, subset_b]: [&Arc<[u32]>; 2],
    [full_a, full_b]: [&[f64]; 2],
    expected_a_argmax: u32,
) -> TestResult {
    let mixed_out = backend.run_step(&BackendStep {
        sequences: vec![
            scheduled_zeroed_sequence(
                0,
                0,
                slot0_pages.to_vec(),
                prompt_a.to_vec(),
                SequenceReadout::LastNewTokenSampled {
                    sampling: RowSamplingMode::Greedy,
                    allowed_token_mask: None,
                    disallowed_token_ids: Arc::default(),
                    sequence_position: 5,
                },
            ),
            scheduled_zeroed_sequence(
                1,
                1,
                slot1_pages.to_vec(),
                prompt_b.to_vec(),
                SequenceReadout::LastNewTokenSelectedLogits {
                    token_ids: Arc::clone(subset_b),
                },
            ),
            scheduled_zeroed_sequence(
                2,
                2,
                slot2_pages.to_vec(),
                prompt_a.to_vec(),
                SequenceReadout::LastNewTokenSelectedLogits {
                    token_ids: Arc::clone(subset_a),
                },
            ),
        ],
    })?;
    let mixed_completion = mixed_out
        .sequences
        .first()
        .and_then(
            |SequenceReadoutOutput {
                 sampled_token_logits,
                 ..
             }| sampled_token_logits.first(),
        )
        .copied()
        .ok_or("missing sampled token in mixed round")?;
    ensure(
        matches!(
            mixed_completion,
            SampledTokenLogit::Sampled(TokenLogit { token_id, .. })
                if token_id == expected_a_argmax
        ),
        "mixed round completion token must match full-logit argmax",
    )?;
    for (seq_idx, reference_row) in [(1_usize, full_b), (2_usize, full_a)] {
        let selected_row = mixed_out
            .sequences
            .get(seq_idx)
            .and_then(
                |SequenceReadoutOutput {
                     selected_token_logit_rows,
                     ..
                 }| selected_token_logit_rows.first(),
            )
            .ok_or("missing selected logits in mixed round")?;
        assert_selected_logits_match_reference(
            selected_row,
            reference_row,
            "mixed round selected logit diverges from full logits",
        )?;
    }
    Ok(())
}

fn run_selected_option_logits_parity(precision: Qwen4CheckpointPrecision, seed: u64) -> TestResult {
    let LoadedTinyQwen4Backend {
        synthetic: _synth,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load(precision, seed)?;

    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let slot1_pages = recurrent_pages_for_group(&backend, 1);
    let slot2_pages = recurrent_pages_for_group(&backend, 2);
    let prompt_a = vec![1_u32, 5, 9, 13, 17];
    let prompt_b = vec![2_u32, 6, 10, 14, 18, 22];

    let full_out = backend.run_step(&BackendStep {
        sequences: vec![
            scheduled_zeroed_sequence(
                0,
                0,
                slot0_pages.clone(),
                prompt_a.clone(),
                SequenceReadout::LastNewTokenLogits,
            ),
            scheduled_zeroed_sequence(
                1,
                1,
                slot1_pages.clone(),
                prompt_b.clone(),
                SequenceReadout::LastNewTokenLogits,
            ),
        ],
    })?;
    let full_a = full_out
        .sequences
        .first()
        .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
        .ok_or("missing full logits for prompt_a")?;
    let full_b = full_out
        .sequences
        .get(1)
        .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
        .ok_or("missing full logits for prompt_b")?;
    let expected_a_argmax = argmax_f64_row(full_a)?;

    let subset_a: Arc<[u32]> = Arc::from([31_u32, 0, 15, 7, 15, 63]);
    let subset_b: Arc<[u32]> = Arc::from([2_u32, 7, 19, 44, 62]);

    let selected_only_out = backend.run_step(&BackendStep {
        sequences: vec![scheduled_zeroed_sequence(
            0,
            0,
            slot0_pages.clone(),
            prompt_a.clone(),
            SequenceReadout::LastNewTokenSelectedLogits {
                token_ids: Arc::clone(&subset_a),
            },
        )],
    })?;
    let selected_a_only = selected_only_out
        .sequences
        .first()
        .and_then(
            |SequenceReadoutOutput {
                 selected_token_logit_rows,
                 ..
             }| selected_token_logit_rows.first(),
        )
        .ok_or("missing selected logits for single sequence")?;
    ensure_eq(
        &selected_a_only.len(),
        &subset_a.len(),
        "selected logit count mismatch",
    )?;
    assert_selected_logits_match_reference(
        selected_a_only,
        full_a,
        "single selected logit diverges from full logits",
    )?;

    assert_identity_selected_readout_matches_reference(&mut backend, &slot0_pages, &subset_a)?;
    assert_mixed_selected_round_matches_reference(
        &mut backend,
        [&slot0_pages, &slot1_pages, &slot2_pages],
        [&prompt_a, &prompt_b],
        [&subset_a, &subset_b],
        [full_a, full_b],
        expected_a_argmax,
    )?;
    assert_invalid_selected_logit_steps_rejected(&mut backend, &slot0_pages)?;
    LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    Ok(())
}

fn tiny_engine_plan_for_profile(
    profile: &BackendProfile,
    max_context_tokens: u64,
    total_kv_pages: u64,
) -> Result<InferenceEnginePlan, Box<dyn Error>> {
    let memory_budget = profile
        .memory_footprint
        .weights_and_workspace_bytes
        .saturating_add(profile.memory_footprint.graph_pool_bytes)
        .saturating_add(
            profile
                .memory_footprint
                .bytes_per_kv_page
                .get()
                .saturating_mul(
                    total_kv_pages.max(profile.kv_pages_per_recurrent_state.saturating_add(3)),
                ),
        )
        .saturating_add(
            profile
                .memory_footprint
                .bytes_per_recurrent_state_slot
                .saturating_mul(profile.memory_footprint.recurrent_state_slot_count),
        );
    let mut plan_budget = CapacityPlan::new(
        SERVED_MODEL_ID,
        max_context_tokens,
        memory_budget,
        profile.memory_footprint.host_pinned_memory_bytes,
        profile,
    )?;
    plan_budget.kv_page_count = plan_budget.kv_page_count.min(total_kv_pages);
    Ok(InferenceEnginePlan::new::<Qwen4CudaBackendError>(
        &plan_budget,
        profile,
    )?)
}

fn run_tiny_mode_parity(
    precision: Qwen4CheckpointPrecision,
    seed: u64,
    prompt: &[u32],
    selected_ids: &Arc<[u32]>,
    embedding_placement: EmbeddingPlacement,
    weight_compression: WeightCompression,
) -> Result<ModeParityOutputs, Box<dyn Error>> {
    let mut cap = LoadedTinyQwen4Backend::tiny_capacity();
    cap.embedding_placement = embedding_placement;
    cap.weight_compression = weight_compression;
    let LoadedTinyQwen4Backend {
        synthetic: _synth,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load_with_capacity(precision, seed, cap)?;
    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let full_out = backend.run_step(&BackendStep {
        sequences: vec![scheduled_zeroed_sequence(
            0,
            0,
            slot0_pages.clone(),
            prompt.to_vec(),
            SequenceReadout::LastNewTokenLogits,
        )],
    })?;
    let full_logits = full_out
        .sequences
        .first()
        .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
        .ok_or("missing full logits")?
        .clone();

    let sel_out = backend.run_step(&BackendStep {
        sequences: vec![scheduled_zeroed_sequence(
            0,
            0,
            slot0_pages,
            prompt.to_vec(),
            SequenceReadout::LastNewTokenSelectedLogits {
                token_ids: Arc::clone(selected_ids),
            },
        )],
    })?;
    let selected_logits = sel_out
        .sequences
        .first()
        .and_then(
            |SequenceReadoutOutput {
                 selected_token_logit_rows,
                 ..
             }| selected_token_logit_rows.first(),
        )
        .ok_or("missing selected logits")?
        .clone();

    let profile: BackendProfile = backend.profile();
    let engine_plan =
        tiny_engine_plan_for_profile(&profile, 64, u64::from(cap.kv_page_count.get()))?;
    let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(backend, &engine_plan)?;
    let gen_id = engine.submit_generation(GenerationRequest {
        prompt_token_ids: prompt.to_vec(),
        max_generated_token_count: NonZeroUsize::MIN.saturating_add(7),
        stop_token_ids: BTreeSet::new(),
        disallowed_token_ids: Arc::default(),
        single_use_token_ids: BTreeSet::new(),
        sampler: Box::new(GreedySampler),
        output_constraint: OutputConstraint::Unconstrained,
        log_probability_request: LogProbabilityRequest::Omitted,
        explicit_snapshot_prefix_token_counts: Vec::new(),
    })??;
    let ids = [gen_id];
    let mut collected = vec![Vec::new()];
    let mut ended = 0_usize;
    step_engine_until_ended(&mut engine, &ids, &mut collected, &mut ended, 1)?;
    LoadedTinyQwen4Backend::close_kernels(engine.into_backend().unload()?)?;
    let generated = collected.pop().unwrap_or_default();
    Ok(ModeParityOutputs {
        full_logits,
        selected_logits,
        generated,
    })
}

type TestResult = Result<(), Box<dyn Error>>;

struct ModeParityOutputs {
    full_logits: Vec<f64>,
    selected_logits: Vec<TokenLogit>,
    generated: Vec<u32>,
}

#[derive(Clone, Copy)]
struct ChunkBoundaryVerifyCase {
    first_row: u32,
    accepted: u32,
}

#[derive(Debug)]
struct TinyDeviceBudget;

impl DeviceProfile for TinyDeviceBudget {
    fn device_name(&self) -> Cow<'_, str> {
        Cow::Borrowed("tiny")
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
        backend.profile().kv_pages_per_recurrent_state > 0
            && backend
                .profile()
                .memory_footprint
                .bytes_per_recurrent_state_slot
                == 0
            && backend
                .profile()
                .memory_footprint
                .recurrent_state_snapshot_slot_count
                == 0,
        "unified pool stores active and snapshot recurrent state in shared KV pages",
    )?;

    let empty = backend.run_step(&BackendStep {
        sequences: Vec::new(),
    })?;
    ensure_eq(&empty.sequences.len(), &0, "empty step sequences")?;

    let prompt: Vec<u32> = vec![
        3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 2, 6, 10, 14,
    ];
    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let slot1_pages = recurrent_pages_for_group(&backend, 1);
    let snap0_pages = recurrent_pages_for_group(&backend, 4);
    let prefill = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0, 1, 5],
                recurrent_state_pages: slot0_pages,
            },
            first_new_token_position: 0,
            new_token_ids: prompt.clone(),
            readout: SequenceReadout::LastNewTokenLogits,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: vec![RecurrentStateSnapshotSave {
                token_count: 16,
                snapshot_kv_pages: snap0_pages.clone(),
            }],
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

    let tail_tokens = prompt.get(16..).ok_or("missing prompt tail")?.to_vec();
    let restored = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 1,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0, 2],
                recurrent_state_pages: slot1_pages,
            },
            first_new_token_position: 16,
            new_token_ids: tail_tokens,
            readout: SequenceReadout::LastNewTokenLogits,
            recurrent_state_source: RecurrentStateSource::Snapshot {
                snapshot_kv_pages: snap0_pages,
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
        "snapshot restore at token 16 must match uninterrupted prefill",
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

    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let slot1_pages = recurrent_pages_for_group(&backend, 1);
    let prefill_logits = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0],
                recurrent_state_pages: slot0_pages,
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
                recurrent_state_pages: slot1_pages,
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
    let mut bad_cap = capacity;
    bad_cap.tokens_per_kv_page = NonZeroU32::MIN.saturating_add(4);
    for (cfg_dims, cfg_cap) in [(bad_dims, capacity), (dims, bad_cap)] {
        ensure(
            matches!(
                Qwen4CudaBackend::load(
                    LoadedTinyQwen4Backend::open_kernels()?,
                    &synth.checkpoint,
                    cfg_dims,
                    Qwen4CheckpointPrecision::Bf16Reference,
                    cfg_cap,
                    Arc::clone(&vocab),
                ),
                Err(Qwen4CudaBackendError::InvalidConfiguration { .. })
            ),
            "invalid load config must return InvalidConfiguration",
        )?;
        CudaDevice::verify_only_visible_released()?;
    }

    let mut backend = Qwen4CudaBackend::load(
        LoadedTinyQwen4Backend::open_kernels()?,
        &synth.checkpoint,
        dims,
        Qwen4CheckpointPrecision::Bf16Reference,
        capacity,
        vocab,
    )?;

    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let assigned_zero = || SequencePagesSource::Assigned {
        kv_pages: vec![0],
        recurrent_state_pages: slot0_pages.clone(),
    };
    let bad_pages = |kv_pages, recurrent_state_pages| SequencePagesSource::Assigned {
        kv_pages,
        recurrent_state_pages,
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
            bad_pages(vec![999], slot0_pages.clone()),
            vec![1],
            RecurrentStateSource::Zeroed,
        ),
        make_invalid_step(
            0,
            bad_pages(Vec::new(), slot0_pages.clone()),
            vec![1],
            RecurrentStateSource::Zeroed,
        ),
        make_invalid_step(
            0,
            bad_pages(vec![0], Vec::new()),
            vec![1],
            RecurrentStateSource::Zeroed,
        ),
        make_invalid_step(
            0,
            assigned_zero(),
            vec![1],
            RecurrentStateSource::Snapshot {
                snapshot_kv_pages: vec![999],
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

    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let slot1_pages = recurrent_pages_for_group(&backend, 1);
    let highest_only = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0],
                recurrent_state_pages: slot0_pages.clone(),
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
                    recurrent_state_pages: slot0_pages,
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
                    recurrent_state_pages: slot1_pages,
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
            Err(Qwen4CudaBackendError::InvalidLogits(_))
        ),
        "empty vocab mixed step must return InvalidLogits",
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
    let nan_slot0_pages = recurrent_pages_for_group(&nan_backend, 0);
    let nan_step = nan_backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0],
                recurrent_state_pages: nan_slot0_pages,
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
    let cases: [(Qwen4CheckpointPrecision, SyntheticTensorMutation, &str); 6] = [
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
        (
            nvfp4,
            SyntheticTensorMutation::Replace {
                name: "mtp.layers.0.mlp.experts.gate_up_proj",
                shape: vec![2],
                dtype: &U8Dtype,
                bytes: vec![0, 1],
            },
            "mismatched bf16 MTP expert gate_up_proj byte length triggers rollback",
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
        ..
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
            startup_execution_plan: None,
            decision_scheduling_policy: DecisionSchedulingPolicy::default(),
            tensor_schemas: synthetic.tensor_schemas,
            device_profile: &device_profile,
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
            "seed": 42,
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
        ..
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
            startup_execution_plan: None,
            decision_scheduling_policy: DecisionSchedulingPolicy::default(),
            tensor_schemas: synthetic.tensor_schemas,
            device_profile: &device_profile,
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
        5e-5,
        0.07,
    )
}

#[test]
fn qwen4_nvfp4_cuda_logits_match_f64_reference_across_prefill_and_decode() -> TestResult {
    run_tier1_reference_parity_check(
        Qwen4CheckpointPrecision::Nvfp4Mixed,
        0x71E1_F404,
        0.9,
        2e-4,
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
            startup_execution_plan: None,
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

#[test]
fn qwen4_35b_capacity_scales_readout_rows_across_memory_budgets() -> TestResult {
    let tight = Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget(25_900_000_000)?;
    ensure(
        tight.recurrent_state_slot_count.get() < 16 && tight.logit_readout_row_capacity.get() == 64,
        &format!("tight budget must clamp logit readout capacity to 64: {tight:?}"),
    )?;
    let mid = Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget(27_000_000_000)?;
    ensure(
        mid.recurrent_state_slot_count.get() >= 16
            && mid.recurrent_state_slot_count.get() < 64
            && mid.logit_readout_row_capacity.get() == mid.recurrent_state_slot_count.get() * 4,
        &format!("mid budget must size logit readout capacity to 4x slots: {mid:?}"),
    )?;
    let rtx_5090 = Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget(32_749_125_632)?;
    ensure(
        rtx_5090.recurrent_state_slot_count.get() >= 64
            && rtx_5090.logit_readout_row_capacity.get() == 256
            && rtx_5090.kv_page_count.get() >= 3_800
            && rtx_5090.max_kv_pages_per_sequence.get() >= 3_800,
        &format!(
            "RTX 5090 uncompressed FP32-state budget must unlock >= 64 slots, 256 logit readout rows, >= 3800 unified pages, and >= 243K max context: {rtx_5090:?}"
        ),
    )?;
    ensure(
        Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget(1_073_741_824).is_err(),
        "1 GiB budget must be rejected",
    )?;
    Ok(())
}

#[test]
fn dropping_loaded_qwen4_backend_on_another_thread_without_unload_releases_gpu_cleanly()
-> TestResult {
    let loaded =
        LoadedTinyQwen4Backend::load(Qwen4CheckpointPrecision::Bf16Reference, 0xD20B_5AFE)?;
    let LoadedTinyQwen4Backend {
        synthetic,
        mut backend,
        ..
    } = loaded;
    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let step_output = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0],
                recurrent_state_pages: slot0_pages,
            },
            first_new_token_position: 0,
            new_token_ids: vec![1],
            readout: SequenceReadout::LastNewTokenLogits,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    ensure_eq(&step_output.sequences.len(), &1, "one sequence readout")?;

    thread::spawn(move || {
        drop(backend);
    })
    .join()
    .map_err(|_| "cross-thread drop panicked")?;
    drop(synthetic);
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn backend_load_frees_weights_cleanly_when_pool_allocation_fails() -> TestResult {
    let dims = tiny_qwen4_dimensions();
    let precision = Qwen4CheckpointPrecision::Bf16Reference;
    let synthetic = SyntheticQwen4Checkpoint::build(&dims, precision, 0xA110_CF11)?;
    let vocabulary_token_ids = Arc::new(AllowedTokenIdSet::every_token_id_below(
        dims.vocabulary_size,
    ));
    let mut overflowing_capacity = LoadedTinyQwen4Backend::tiny_capacity();
    overflowing_capacity.kv_page_count = NonZeroU32::MAX;
    let outcome = Qwen4CudaBackend::load(
        LoadedTinyQwen4Backend::open_kernels()?,
        &synthetic.checkpoint,
        dims,
        precision,
        overflowing_capacity,
        vocabulary_token_ids,
    );
    ensure(
        matches!(
            outcome,
            Err(Qwen4CudaBackendError::ByteSizeOverflow | Qwen4CudaBackendError::CudaDriver(_))
        ),
        "overflowing KV pool capacity must fail cleanly after loading weights",
    )?;
    drop(synthetic);
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn filtered_highest_vocabulary_logit_matches_fallback_and_mixed_round() -> TestResult {
    let LoadedTinyQwen4Backend {
        synthetic,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load(Qwen4CheckpointPrecision::Bf16Reference, 0xF117_E4ED)?;

    let full_step = backend.run_step(&BackendStep {
        sequences: vec![scheduled_filtered_sequence(
            &backend,
            0,
            0,
            SequenceReadout::LastNewTokenLogits,
        )],
    })?;
    let full_logits = full_step
        .sequences
        .first()
        .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
        .ok_or("missing full logits row")?;
    let expected_top = HighestLogit::of_logits(full_logits.clone(), |_| true)?;
    let HighestLogit::Finite(TokenLogit {
        token_id: top_token_id,
        ..
    }) = expected_top
    else {
        return Err("expected finite top logit".into());
    };
    let disallowed = Arc::new(BTreeSet::from([top_token_id]));
    let expected_second = HighestLogit::of_logits(full_logits.clone(), |token_id| {
        !disallowed.contains(&token_id)
    })?;

    let filtered_fallback = backend.run_step(&BackendStep {
        sequences: vec![scheduled_filtered_sequence(
            &backend,
            0,
            0,
            SequenceReadout::LastNewTokenFilteredArgmaxAndLogit {
                disallowed_token_ids: Arc::clone(&disallowed),
            },
        )],
    })?;
    ensure_eq(
        &filtered_fallback.sequences.first().and_then(
            |SequenceReadoutOutput {
                 highest_vocabulary_logits,
                 ..
             }| highest_vocabulary_logits.first().copied(),
        ),
        &Some(expected_second),
        "disallowed top token must fall back to exact second-highest logit",
    )?;

    let filtered_fast_path = backend.run_step(&BackendStep {
        sequences: vec![scheduled_filtered_sequence(
            &backend,
            0,
            0,
            SequenceReadout::LastNewTokenFilteredArgmaxAndLogit {
                disallowed_token_ids: Arc::new(BTreeSet::from([top_token_id.wrapping_add(1)])),
            },
        )],
    })?;
    ensure_eq(
        &filtered_fast_path.sequences.first().and_then(
            |SequenceReadoutOutput {
                 highest_vocabulary_logits,
                 ..
             }| highest_vocabulary_logits.first().copied(),
        ),
        &Some(expected_top),
        "non-disallowed top token must match unfiltered highest logit on fast path",
    )?;

    let mixed_round = backend.run_step(&BackendStep {
        sequences: vec![
            scheduled_filtered_sequence(&backend, 0, 0, SequenceReadout::LastNewTokenLogits),
            scheduled_filtered_sequence(
                &backend,
                1,
                1,
                SequenceReadout::LastNewTokenFilteredArgmaxAndLogit {
                    disallowed_token_ids: disallowed,
                },
            ),
        ],
    })?;
    ensure_eq(
        &mixed_round.sequences.get(1).and_then(
            |SequenceReadoutOutput {
                 highest_vocabulary_logits,
                 ..
             }| highest_vocabulary_logits.first().copied(),
        ),
        &Some(expected_second),
        "mixed full-logit round must apply disallowed filter",
    )?;

    backend.unload()?;
    drop(synthetic);
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn qwen4_gpu_sampling_bucketed_graphs_apply_masks_and_mixed_readouts() -> TestResult {
    let LoadedTinyQwen4Backend {
        synthetic,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load(Qwen4CheckpointPrecision::Bf16Reference, 0x5A39_1E04)?;
    let spec = TopKTopPSpec::new(0.8, NonZeroU32::new(8).ok_or("non-zero")?, 0.9, 1234)
        .ok_or("valid spec")?;
    let odd_mask = Arc::new(AllowedTokenIdSet {
        bit_words: vec![0xAAAA_AAAA_u32; 2],
    });

    let init_sequences: Vec<ScheduledSequence> = (0_u32..3)
        .map(|slot| ScheduledSequence {
            sequence_slot: slot,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![slot],
                recurrent_state_pages: recurrent_pages_for_group(&backend, slot),
            },
            first_new_token_position: 0,
            new_token_ids: vec![slot.saturating_add(1)],
            readout: SequenceReadout::Nothing,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        })
        .collect();
    backend.run_step(&BackendStep {
        sequences: init_sequences,
    })?;

    let resident_seq = |slot, pos, tok, readout| ScheduledSequence {
        sequence_slot: slot,
        pages_source: SequencePagesSource::Resident,
        first_new_token_position: pos,
        new_token_ids: vec![tok],
        readout,
        recurrent_state_source: RecurrentStateSource::Resident,
        recurrent_state_snapshot_saves: Vec::new(),
    };
    let padded_out = backend.run_step(&BackendStep {
        sequences: vec![
            resident_seq(
                0,
                1,
                2,
                SequenceReadout::LastNewTokenSampled {
                    sampling: RowSamplingMode::TopKTopP(spec),
                    allowed_token_mask: Some(Arc::clone(&odd_mask)),
                    disallowed_token_ids: Arc::new(BTreeSet::from([1])),
                    sequence_position: 1,
                },
            ),
            resident_seq(1, 1, 3, SequenceReadout::LastNewTokenHighestVocabularyLogit),
            resident_seq(
                2,
                1,
                4,
                SequenceReadout::LastNewTokenFilteredArgmaxAndLogit {
                    disallowed_token_ids: Arc::new(BTreeSet::from([0])),
                },
            ),
        ],
    })?;
    let sampled_first = padded_out
        .sequences
        .first()
        .and_then(
            |SequenceReadoutOutput {
                 sampled_token_logits,
                 ..
             }| sampled_token_logits.first().copied(),
        )
        .ok_or("missing GPU sampled output")?;
    ensure(
        matches!(sampled_first, SampledTokenLogit::Sampled(TokenLogit { token_id, .. }) if token_id != 1 && odd_mask.contains(token_id)),
        "GPU sampled token must obey both bitmask and disallowed set",
    )?;
    ensure(
        padded_out.sequences.get(1).is_some_and(
            |SequenceReadoutOutput {
                 highest_vocabulary_logits,
                 ..
             }| highest_vocabulary_logits.len() == 1,
        ) && padded_out.sequences.get(2).is_some_and(
            |SequenceReadoutOutput {
                 highest_vocabulary_logits,
                 ..
             }| highest_vocabulary_logits.len() == 1,
        ),
        "mixed GPU-sampled round must also populate highest and filtered-argmax sequences",
    )?;

    backend.unload()?;
    drop(synthetic);
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn qwen4_oversized_disallowed_token_set_fails_without_leaking_gpu_state() -> TestResult {
    let LoadedTinyQwen4Backend {
        synthetic,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load(Qwen4CheckpointPrecision::Bf16Reference, 0x5A39_1E06)?;
    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let overflow_err = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0],
                recurrent_state_pages: slot0_pages,
            },
            first_new_token_position: 0,
            new_token_ids: vec![7],
            readout: SequenceReadout::LastNewTokenSampled {
                sampling: RowSamplingMode::Greedy,
                allowed_token_mask: None,
                disallowed_token_ids: Arc::new((0_u32..5000).collect()),
                sequence_position: 1,
            },
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    });
    ensure(
        matches!(overflow_err, Err(Qwen4CudaBackendError::InvalidStep { .. })),
        "over-capacity disallowed token set must fail cleanly without leaking GPU state",
    )?;
    backend.unload()?;
    drop(synthetic);
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn qwen4_mixed_full_logit_and_sampled_round_uses_cpu_fallback() -> TestResult {
    let LoadedTinyQwen4Backend {
        synthetic,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load(Qwen4CheckpointPrecision::Bf16Reference, 0x5A39_1E05)?;
    let spec = TopKTopPSpec::new(0.8, NonZeroU32::new(8).ok_or("non-zero")?, 0.9, 5678)
        .ok_or("valid spec")?;
    let odd_mask = Arc::new(AllowedTokenIdSet {
        bit_words: vec![0xAAAA_AAAA_u32; 2],
    });

    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let slot1_pages = recurrent_pages_for_group(&backend, 1);
    let mixed = backend.run_step(&BackendStep {
        sequences: vec![
            ScheduledSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![0],
                    recurrent_state_pages: slot0_pages,
                },
                first_new_token_position: 0,
                new_token_ids: vec![5],
                readout: SequenceReadout::LastNewTokenLogits,
                recurrent_state_source: RecurrentStateSource::Zeroed,
                recurrent_state_snapshot_saves: Vec::new(),
            },
            ScheduledSequence {
                sequence_slot: 1,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![1],
                    recurrent_state_pages: slot1_pages,
                },
                first_new_token_position: 0,
                new_token_ids: vec![6],
                readout: SequenceReadout::LastNewTokenSampled {
                    sampling: RowSamplingMode::TopKTopP(spec),
                    allowed_token_mask: Some(Arc::clone(&odd_mask)),
                    disallowed_token_ids: Arc::new(BTreeSet::new()),
                    sequence_position: 1,
                },
                recurrent_state_source: RecurrentStateSource::Zeroed,
                recurrent_state_snapshot_saves: Vec::new(),
            },
        ],
    })?;
    let sampled = mixed
        .sequences
        .get(1)
        .and_then(
            |SequenceReadoutOutput {
                 sampled_token_logits,
                 ..
             }| sampled_token_logits.first().copied(),
        )
        .ok_or("missing CPU fallback sampled token")?;
    ensure(
        matches!(sampled, SampledTokenLogit::Sampled(TokenLogit { token_id, .. }) if odd_mask.contains(token_id)),
        "mixed full-logit round must produce masked CPU fallback sampled token",
    )?;

    backend.unload()?;
    drop(synthetic);
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn qwen4_mixed_prefill_and_decode_split_gdn_and_piecewise_graph_match_separate_steps() -> TestResult
{
    let LoadedTinyQwen4Backend {
        synthetic,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load(Qwen4CheckpointPrecision::Nvfp4Mixed, 0x5A39_1E07)?;

    let slot_pages: Vec<Vec<u32>> = (0_u32..4)
        .map(|slot| recurrent_pages_for_group(&backend, slot))
        .collect();
    let new_prefill =
        |slot, tokens, readout| new_prefill_sequence(&slot_pages, slot, tokens, readout);
    let resident_decode = |slot: u32, pos: u32, token: u32, readout| ScheduledSequence {
        sequence_slot: slot,
        pages_source: SequencePagesSource::Resident,
        first_new_token_position: pos,
        new_token_ids: vec![token],
        readout,
        recurrent_state_source: RecurrentStateSource::Resident,
        recurrent_state_snapshot_saves: Vec::new(),
    };

    let ref_a = backend.run_step(&BackendStep {
        sequences: vec![new_prefill(
            0,
            vec![1, 2, 3],
            SequenceReadout::LastNewTokenLogits,
        )],
    })?;
    backend.run_step(&BackendStep {
        sequences: vec![new_prefill(1, vec![4, 5], SequenceReadout::Nothing)],
    })?;
    let ref_b = backend.run_step(&BackendStep {
        sequences: vec![resident_decode(
            1,
            2,
            6,
            SequenceReadout::LastNewTokenLogits,
        )],
    })?;
    let ref_c = backend.run_step(&BackendStep {
        sequences: vec![new_prefill(
            2,
            vec![7, 8, 9, 10],
            SequenceReadout::LastNewTokenLogits,
        )],
    })?;

    for _ in 0..2 {
        backend.run_step(&BackendStep {
            sequences: vec![new_prefill(1, vec![4, 5], SequenceReadout::Nothing)],
        })?;
        let mixed = backend.run_step(&BackendStep {
            sequences: vec![
                new_prefill(0, vec![1, 2, 3], SequenceReadout::LastNewTokenLogits),
                resident_decode(1, 2, 6, SequenceReadout::LastNewTokenLogits),
                new_prefill(2, vec![7, 8, 9, 10], SequenceReadout::LastNewTokenLogits),
            ],
        })?;
        ensure_eq(
            &mixed
                .sequences
                .first()
                .map(|SequenceReadoutOutput { vectors, .. }| vectors),
            &ref_a
                .sequences
                .first()
                .map(|SequenceReadoutOutput { vectors, .. }| vectors),
            "mixed prefill A must match isolated prefill A bit-for-bit",
        )?;
        ensure_eq(
            &mixed
                .sequences
                .get(1)
                .map(|SequenceReadoutOutput { vectors, .. }| vectors),
            &ref_b
                .sequences
                .first()
                .map(|SequenceReadoutOutput { vectors, .. }| vectors),
            "mixed decode B must match isolated decode B bit-for-bit",
        )?;
        ensure_eq(
            &mixed
                .sequences
                .get(2)
                .map(|SequenceReadoutOutput { vectors, .. }| vectors),
            &ref_c
                .sequences
                .first()
                .map(|SequenceReadoutOutput { vectors, .. }| vectors),
            "mixed prefill C must match isolated prefill C bit-for-bit",
        )?;
    }

    backend.unload()?;
    drop(synthetic);
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}

#[test]
fn mtp_draft_step_matches_f64_reference_module_on_synthetic_bf16_checkpoint() -> TestResult {
    let dims = tiny_qwen4_dimensions();
    let ref_dims = reference_dimensions_of(&dims);
    let LoadedTinyQwen4Backend {
        synthetic,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load(Qwen4CheckpointPrecision::Bf16Reference, 0x771A)?;
    let ref_model =
        Qwen4ReferenceModel::load(&synthetic.checkpoint, ref_dims, ReferenceWeightFormat::Bf16)?;
    let ref_mtp = ReferenceMtpModule::load(&synthetic.checkpoint, ref_dims)?;

    let prompt = vec![1_u32, 3, 5, 7];
    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let prefill = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0],
                recurrent_state_pages: slot0_pages,
            },
            first_new_token_position: 0,
            new_token_ids: prompt.clone(),
            readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    let next_tok = match prefill
        .sequences
        .first()
        .and_then(
            |SequenceReadoutOutput {
                 highest_vocabulary_logits,
                 ..
             }| highest_vocabulary_logits.first(),
        )
        .copied()
        .ok_or("missing prefill argmax")?
    {
        HighestLogit::Finite(TokenLogit { token_id, .. }) => token_id,
        HighestLogit::NonFinite { .. } => {
            return Err("expected finite prefill argmax".into());
        }
    };

    let cuda_d1 = run_cuda_mtp_draft_token(&mut backend, 3, next_tok, true, false)?;
    let cuda_d2 = run_cuda_mtp_draft_token(&mut backend, 4, cuda_d1, false, true)?;

    let hyper_states = ref_model.forward_sequence_hyper_states(&prompt)?;
    let mut d1_tokens = prompt.get(1..).ok_or("missing shifted prompt")?.to_vec();
    d1_tokens.push(next_tok);
    let ref_d1_out = ref_mtp.forward_sequence(&hyper_states, &d1_tokens)?;
    let ref_d1 = argmax_f64_row(ref_d1_out.logits.last().ok_or("missing ref d1 logits")?)?;
    ensure_eq(
        &cuda_d1,
        &ref_d1,
        "CUDA MTP d1 draft must match f64 reference",
    )?;

    let mut d2_hyper = hyper_states;
    d2_hyper.push(
        ref_d1_out
            .hyper_states
            .last()
            .cloned()
            .ok_or("missing ref d1 hyper state")?,
    );
    d1_tokens.push(ref_d1);
    let ref_d2_out = ref_mtp.forward_sequence(&d2_hyper, &d1_tokens)?;
    let ref_d2 = argmax_f64_row(ref_d2_out.logits.last().ok_or("missing ref d2 logits")?)?;
    ensure_eq(
        &cuda_d2,
        &ref_d2,
        "CUDA MTP d2 draft must match f64 reference",
    )?;
    ensure(
        matches!(
            ref_mtp.forward_sequence(&d2_hyper, &[999]),
            Err(Qwen4F64ReferenceError::TokenOutOfVocabulary { .. })
        ),
        "out of vocabulary token must be rejected by ReferenceMtpModule",
    )?;
    ensure(
        ref_mtp.lm_head_argmax(&vec![0.0; dims.hidden_size.get() as usize])
            < dims.vocabulary_size.get(),
        "lm_head_argmax must return an in-vocabulary token ID",
    )?;

    LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    Ok(())
}

#[test]
fn speculative_inference_engine_matches_non_speculative_greedy_on_bf16_and_nvfp4() -> TestResult {
    let dims = tiny_qwen4_dimensions();
    let prompts = vec![
        vec![
            1_u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
        ],
        vec![
            1_u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 21, 22,
        ],
        vec![2_u32, 4, 6, 8, 10, 12],
    ];
    for (precision, seed) in [
        (Qwen4CheckpointPrecision::Bf16Reference, 0x5EC0_0001),
        (Qwen4CheckpointPrecision::Nvfp4Mixed, 0x5EC0_0002),
    ] {
        let synthetic = SyntheticQwen4Checkpoint::build(&dims, precision, seed)?;
        let baseline =
            run_synthetic_engine_generation(&synthetic, precision, 0, &prompts, 22, || {
                Box::new(GreedySampler)
            })?;
        let speculative =
            run_synthetic_engine_generation(&synthetic, precision, 3, &prompts, 22, || {
                Box::new(GreedySampler)
            })?;
        ensure_eq(
            &speculative,
            &baseline,
            &format!("greedy speculative k=3 must match k=0 bit-for-bit ({precision:?})"),
        )?;

        let sampler = TopKTopPSampler::new(TopKTopPParameters {
            temperature: 0.8,
            top_k: NonZeroU32::new(8).unwrap_or(NonZeroU32::MIN),
            top_p: 0.9,
            seed: 42,
        })?;
        let single_prompt = prompts.get(..1).ok_or("missing first prompt")?;
        let stochastic = run_synthetic_engine_generation(
            &synthetic,
            precision,
            3,
            single_prompt,
            12,
            move || Box::new(sampler),
        )?;
        ensure_eq(
            &stochastic.first().map(Vec::len),
            &Some(12),
            "stochastic speculative decode must emit requested token count",
        )?;
    }
    Ok(())
}

#[test]
fn mtp_draft_and_verify_commit_error_paths_fail_cleanly_without_leaking() -> TestResult {
    let LoadedTinyQwen4Backend {
        synthetic: _synth,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load(Qwen4CheckpointPrecision::Bf16Reference, 0x771B)?;

    ensure(
        backend.run_mtp_draft_step(&[])?.is_empty(),
        "empty MTP draft step must succeed with empty output",
    )?;
    backend.commit_speculative_verification(&[])?;
    ensure(
        matches!(
            backend.commit_speculative_verification(&[SpeculativeVerificationCommit {
                sequence_slot: 0,
                confirmed_token_count: 1,
            }]),
            Err(Qwen4CudaBackendError::InvalidStep { .. })
        ),
        "committing without pending verify must fail",
    )?;
    ensure(
        matches!(
            backend.run_mtp_draft_step(&[MtpDraftSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Resident,
                first_mtp_position: 0,
                token_ids: Vec::new(),
                commits_mtp_state: true,
                reset_speculative_tail_from_committed: false,
                draft_readout: None,
            }]),
            Err(Qwen4CudaBackendError::InvalidStep { .. })
        ),
        "empty MTP draft tokens must fail",
    )?;
    ensure(
        matches!(
            backend.run_mtp_draft_step(&[MtpDraftSequence {
                sequence_slot: 99,
                pages_source: SequencePagesSource::Resident,
                first_mtp_position: 0,
                token_ids: vec![1],
                commits_mtp_state: true,
                reset_speculative_tail_from_committed: false,
                draft_readout: None,
            }]),
            Err(Qwen4CudaBackendError::InvalidStep { .. })
        ),
        "out-of-range MTP draft slot must fail",
    )?;

    assert_invalid_speculative_verify_steps_rejected(&mut backend)?;
    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let make_verify_row = |pos, draft| SpeculativeVerifyRow {
        sampling: RowSamplingMode::Greedy,
        allowed_token_mask: None,
        disallowed_token_ids: Arc::default(),
        sequence_position: pos,
        draft_token_id: draft,
    };
    let verify_out = backend.run_step(&BackendStep {
        sequences: vec![ScheduledSequence {
            sequence_slot: 0,
            pages_source: SequencePagesSource::Assigned {
                kv_pages: vec![0],
                recurrent_state_pages: slot0_pages,
            },
            first_new_token_position: 0,
            new_token_ids: vec![1, 2],
            readout: SequenceReadout::EveryNewTokenSpeculativeVerify {
                rows: vec![make_verify_row(1, Some(2)), make_verify_row(2, None)],
            },
            recurrent_state_source: RecurrentStateSource::Zeroed,
            recurrent_state_snapshot_saves: Vec::new(),
        }],
    })?;
    ensure(
        !verify_out.sequences.is_empty(),
        "deferred verify step must return sequence output",
    )?;
    ensure(
        matches!(
            backend.commit_speculative_verification(&[SpeculativeVerificationCommit {
                sequence_slot: 0,
                confirmed_token_count: 9,
            }]),
            Err(Qwen4CudaBackendError::InvalidStep { .. })
        ),
        "out-of-range confirmed count must fail",
    )?;

    LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    Ok(())
}

#[test]
fn deferred_verify_across_gdn_chunk_boundaries_matches_unbatched_for_all_accept_counts()
-> TestResult {
    run_chunk_boundary_verify_precision(Qwen4CheckpointPrecision::Bf16Reference, 0xC405_0001)?;
    run_chunk_boundary_verify_precision(Qwen4CheckpointPrecision::Nvfp4Mixed, 0xC405_0002)
}

#[test]
fn gpu_chained_mtp_draft_matches_step_by_step_for_variable_initial_step_and_single_use_tokens()
-> TestResult {
    run_gpu_mtp_chain_precision(Qwen4CheckpointPrecision::Bf16Reference, 0xC406_0001)?;
    run_gpu_mtp_chain_precision(Qwen4CheckpointPrecision::Nvfp4Mixed, 0xC406_0002)
}

#[test]
fn selected_option_logits_match_full_logits_for_single_and_mixed_rounds() -> TestResult {
    run_selected_option_logits_parity(Qwen4CheckpointPrecision::Bf16Reference, 0xC407_0001)?;
    run_selected_option_logits_parity(Qwen4CheckpointPrecision::Nvfp4Mixed, 0xC407_0002)
}

#[test]
fn nvfp4_snapshot_save_and_restore_matches_cold_prefill_logits() -> TestResult {
    for (precision, max_allowed_diff) in [
        (Qwen4CheckpointPrecision::Bf16Reference, 1e-4_f64),
        (Qwen4CheckpointPrecision::Nvfp4Mixed, 5e-2_f64),
    ] {
        let LoadedTinyQwen4Backend {
            synthetic: _synth,
            mut backend,
            ..
        } = LoadedTinyQwen4Backend::load(precision, 0xC408_0001)?;

        let slot0_pages = recurrent_pages_for_group(&backend, 0);
        let slot1_pages = recurrent_pages_for_group(&backend, 1);
        let slot2_pages = recurrent_pages_for_group(&backend, 2);
        let snap_pages = recurrent_pages_for_group(&backend, 3);
        let full_prompt: Vec<u32> = (1_u32..=20).collect();

        let cold = backend.run_step(&BackendStep {
            sequences: vec![ScheduledSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![0, 1],
                    recurrent_state_pages: slot0_pages,
                },
                first_new_token_position: 0,
                new_token_ids: full_prompt.clone(),
                readout: SequenceReadout::LastNewTokenLogits,
                recurrent_state_source: RecurrentStateSource::Zeroed,
                recurrent_state_snapshot_saves: Vec::new(),
            }],
        })?;
        let cold_logits = cold
            .sequences
            .first()
            .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
            .ok_or("missing cold logits")?;

        drop(backend.run_step(&BackendStep {
            sequences: vec![ScheduledSequence {
                sequence_slot: 1,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![2],
                    recurrent_state_pages: slot1_pages,
                },
                first_new_token_position: 0,
                new_token_ids: full_prompt.get(..16).ok_or("prefix slice")?.to_vec(),
                readout: SequenceReadout::Nothing,
                recurrent_state_source: RecurrentStateSource::Zeroed,
                recurrent_state_snapshot_saves: vec![RecurrentStateSnapshotSave {
                    token_count: 16,
                    snapshot_kv_pages: snap_pages.clone(),
                }],
            }],
        })?);

        let resumed = backend.run_step(&BackendStep {
            sequences: vec![ScheduledSequence {
                sequence_slot: 2,
                pages_source: SequencePagesSource::Assigned {
                    kv_pages: vec![2, 3],
                    recurrent_state_pages: slot2_pages,
                },
                first_new_token_position: 16,
                new_token_ids: full_prompt.get(16..).ok_or("suffix slice")?.to_vec(),
                readout: SequenceReadout::LastNewTokenLogits,
                recurrent_state_source: RecurrentStateSource::Snapshot {
                    snapshot_kv_pages: snap_pages,
                },
                recurrent_state_snapshot_saves: Vec::new(),
            }],
        })?;
        let resumed_logits = resumed
            .sequences
            .first()
            .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
            .ok_or("missing resumed logits")?;

        let max_diff = cold_logits
            .iter()
            .zip(resumed_logits)
            .map(|(&left, &right)| (left - right).abs())
            .fold(0.0_f64, f64::max);
        let cold_argmax = cold_logits
            .iter()
            .enumerate()
            .max_by(|&(_, left), &(_, right)| left.total_cmp(right))
            .map(|(index, _)| index);
        let resumed_argmax = resumed_logits
            .iter()
            .enumerate()
            .max_by(|&(_, left), &(_, right)| left.total_cmp(right))
            .map(|(index, _)| index);
        ensure(
            max_diff <= max_allowed_diff && cold_argmax == resumed_argmax,
            &format!(
                "{precision:?} snapshot restore diverged from cold prefill: max_diff={max_diff:.6e} cold_argmax={cold_argmax:?} resumed_argmax={resumed_argmax:?}"
            ),
        )?;

        LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    }
    Ok(())
}

#[test]
fn cuda_preemption_and_recompute_matches_uninterrupted_tokens() -> TestResult {
    let dims = tiny_qwen4_dimensions();
    let precision = Qwen4CheckpointPrecision::Nvfp4Mixed;
    let synthetic = SyntheticQwen4Checkpoint::build(&dims, precision, 0xC409_0001)?;
    let prompt_a = vec![1_u32, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27];
    let prompt_b = vec![2_u32, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28];

    let solo_a = run_synthetic_engine_generation(
        &synthetic,
        precision,
        0,
        slice::from_ref(&prompt_a),
        6,
        || Box::new(GreedySampler),
    )?;
    let solo_b = run_synthetic_engine_generation(
        &synthetic,
        precision,
        0,
        slice::from_ref(&prompt_b),
        6,
        || Box::new(GreedySampler),
    )?;

    let mut tight_capacity = LoadedTinyQwen4Backend::tiny_capacity();
    tight_capacity.kv_page_count = NonZeroU32::MIN.saturating_add(26);
    let vocab = Arc::new(AllowedTokenIdSet::every_token_id_below(
        dims.vocabulary_size,
    ));
    let backend = Qwen4CudaBackend::load(
        LoadedTinyQwen4Backend::open_kernels()?,
        &synthetic.checkpoint,
        dims,
        precision,
        tight_capacity,
        vocab,
    )?;
    let profile = backend.profile();
    let total_kv_pages = u64::from(tight_capacity.kv_page_count.get());
    let memory_budget = profile
        .memory_footprint
        .weights_and_workspace_bytes
        .saturating_add(profile.memory_footprint.graph_pool_bytes)
        .saturating_add(
            profile
                .memory_footprint
                .bytes_per_kv_page
                .get()
                .saturating_mul(
                    total_kv_pages.max(profile.kv_pages_per_recurrent_state.saturating_add(3)),
                ),
        )
        .saturating_add(
            profile
                .memory_footprint
                .bytes_per_recurrent_state_slot
                .saturating_mul(profile.memory_footprint.recurrent_state_slot_count),
        );
    let mut plan_budget = CapacityPlan::new(
        SERVED_MODEL_ID,
        64,
        memory_budget,
        profile.memory_footprint.host_pinned_memory_bytes,
        &profile,
    )?;
    plan_budget.kv_page_count = plan_budget.kv_page_count.min(total_kv_pages);
    let engine_plan = InferenceEnginePlan::new::<Qwen4CudaBackendError>(&plan_budget, &profile)?;
    let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(backend, &engine_plan)?;

    let make_req = |prompt: Vec<u32>| GenerationRequest {
        prompt_token_ids: prompt,
        max_generated_token_count: NonZeroUsize::MIN.saturating_add(5),
        stop_token_ids: BTreeSet::new(),
        disallowed_token_ids: Arc::default(),
        single_use_token_ids: BTreeSet::new(),
        sampler: Box::new(GreedySampler),
        output_constraint: OutputConstraint::Unconstrained,
        log_probability_request: LogProbabilityRequest::Omitted,
        explicit_snapshot_prefix_token_counts: Vec::new(),
    };
    let id_a = engine.submit_generation(make_req(prompt_a))??;
    let id_b = engine.submit_generation(make_req(prompt_b))??;
    let ids = [id_a, id_b];
    let mut collected = vec![Vec::new(), Vec::new()];
    let mut ended = 0_usize;
    step_engine_until_ended(&mut engine, &ids, &mut collected, &mut ended, 2)?;
    LoadedTinyQwen4Backend::close_kernels(engine.into_backend().unload()?)?;

    ensure_eq(
        &collected.first(),
        &solo_a.first(),
        "preempted/recomputed sequence A diverged from uninterrupted run",
    )?;
    ensure_eq(
        &collected.get(1),
        &solo_b.first(),
        "preempted/recomputed sequence B diverged from uninterrupted run",
    )?;
    Ok(())
}

#[test]
fn gpu_top_k_top_p_sampler_matches_cpu_sampler_across_philox_seeds() -> TestResult {
    let LoadedTinyQwen4Backend {
        synthetic: _synth,
        mut backend,
        ..
    } = LoadedTinyQwen4Backend::load(Qwen4CheckpointPrecision::Nvfp4Mixed, 0xC40A_0001)?;

    let slot0_pages = recurrent_pages_for_group(&backend, 0);
    let prompt = vec![1_u32, 7, 13, 19, 25];
    let full = backend.run_step(&BackendStep {
        sequences: vec![scheduled_zeroed_sequence(
            0,
            0,
            slot0_pages.clone(),
            prompt.clone(),
            SequenceReadout::LastNewTokenLogits,
        )],
    })?;
    let ref_logits = full
        .sequences
        .first()
        .and_then(|SequenceReadoutOutput { vectors, .. }| vectors.first())
        .ok_or("missing reference logits")?
        .clone();
    let finite_logits = FiniteLogits::new(ref_logits)?;
    let top_k = NonZeroU32::new(8).ok_or("non-zero top_k")?;
    let seq_pos = u32::try_from(prompt.len())?;

    for seed in [11_u64, 42, 1337, 99_991, 0xDEAD_BEEF] {
        let spec = TopKTopPSpec::new(0.85, top_k, 0.9, seed).ok_or("invalid TopKTopPSpec")?;
        let cpu_draw = TopKTopPSampler::from_spec(spec).sample(&finite_logits, seq_pos);
        let gpu_out = backend.run_step(&BackendStep {
            sequences: vec![scheduled_zeroed_sequence(
                0,
                0,
                slot0_pages.clone(),
                prompt.clone(),
                SequenceReadout::LastNewTokenSampled {
                    sampling: RowSamplingMode::TopKTopP(spec),
                    allowed_token_mask: None,
                    disallowed_token_ids: Arc::default(),
                    sequence_position: seq_pos,
                },
            )],
        })?;
        let &SampledTokenLogit::Sampled(gpu_draw) = gpu_out
            .sequences
            .first()
            .and_then(
                |SequenceReadoutOutput {
                     sampled_token_logits,
                     ..
                 }| sampled_token_logits.first(),
            )
            .ok_or("missing GPU sampled token")?
        else {
            return Err("unexpected non-sampled GPU output".into());
        };
        ensure_eq(
            &gpu_draw.token_id,
            &cpu_draw.token_id,
            &format!("GPU vs CPU TopKTopP token mismatch for seed {seed}"),
        )?;
        ensure(
            (gpu_draw.logit - cpu_draw.logit).abs() <= 1e-4,
            &format!("GPU vs CPU TopKTopP logit mismatch for seed {seed}"),
        )?;
    }

    LoadedTinyQwen4Backend::close_kernels(backend.unload()?)?;
    Ok(())
}

#[test]
fn mapped_host_embed_and_dfloat11_compression_match_device_uncompressed_bit_for_bit() -> TestResult
{
    let seed = 0xDF11_2026_u64;
    let precision = Qwen4CheckpointPrecision::Nvfp4Mixed;
    let prompt = [1_u32, 7, 13, 19, 25, 31, 5, 11];
    let selected_ids: Arc<[u32]> = Arc::from([0_u32, 3, 17, 31, 47, 63]);

    let ModeParityOutputs {
        full_logits: ref_full,
        selected_logits: ref_sel,
        generated: ref_gen,
    } = run_tiny_mode_parity(
        precision,
        seed,
        &prompt,
        &selected_ids,
        EmbeddingPlacement::Device,
        WeightCompression::None,
    )?;
    let ModeParityOutputs {
        full_logits: opt_full,
        selected_logits: opt_sel,
        generated: opt_gen,
    } = run_tiny_mode_parity(
        precision,
        seed,
        &prompt,
        &selected_ids,
        EmbeddingPlacement::MappedPinnedHost,
        WeightCompression::Dfloat11StaticBf16,
    )?;

    let ref_bits: Vec<u64> = ref_full.iter().copied().map(f64::to_bits).collect();
    let opt_bits: Vec<u64> = opt_full.iter().copied().map(f64::to_bits).collect();
    ensure_eq(
        &opt_bits,
        &ref_bits,
        "MappedPinnedHost + DFloat11StaticBf16 full logits must be bit-identical to Device + None",
    )?;
    ensure_eq(
        &opt_sel,
        &ref_sel,
        "MappedPinnedHost + DFloat11StaticBf16 selected logits must be bit-identical to Device + None",
    )?;
    ensure_eq(
        &opt_gen,
        &ref_gen,
        "MappedPinnedHost + DFloat11StaticBf16 speculative generation must match Device + None",
    )?;
    Ok(())
}

#[test]
fn bounded_mtp_kv_ring_clamp_wraparound_and_prefix_snapshot_restore_match_solo() -> TestResult {
    let seed = 0xA1B2_C3D4_u64;
    let precision = Qwen4CheckpointPrecision::Nvfp4Mixed;
    let shared_prefix: Vec<u32> = (1_u32..=24).collect();
    let mut prompt_a = shared_prefix.clone();
    prompt_a.extend([41_u32, 42, 43, 44]);
    let mut prompt_b = shared_prefix;
    prompt_b.extend([51_u32, 52, 53, 54]);

    let mut cap = LoadedTinyQwen4Backend::tiny_capacity();
    cap.max_tokens_per_step = NonZeroU32::MIN.saturating_add(63);
    cap.max_kv_pages_per_sequence = NonZeroU32::MIN.saturating_add(7);
    cap.logit_readout_row_capacity = NonZeroU32::MIN.saturating_add(63);
    cap.mtp_draft_kv_window_tokens = NonZeroU32::MIN.saturating_add(7);

    let LoadedTinyQwen4Backend {
        synthetic: _synth,
        backend,
        ..
    } = LoadedTinyQwen4Backend::load_with_capacity(precision, seed, cap)?;
    let backend = backend.with_max_speculative_draft_tokens(3);
    let profile: BackendProfile = backend.profile();
    let engine_plan =
        tiny_engine_plan_for_profile(&profile, 128, u64::from(cap.kv_page_count.get()))?;
    let mut engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(backend, &engine_plan)?;

    let make_req = |prompt: Vec<u32>, explicit_snapshots: Vec<usize>| GenerationRequest {
        prompt_token_ids: prompt,
        max_generated_token_count: NonZeroUsize::MIN.saturating_add(9),
        stop_token_ids: BTreeSet::new(),
        disallowed_token_ids: Arc::default(),
        single_use_token_ids: BTreeSet::new(),
        sampler: Box::new(GreedySampler),
        output_constraint: OutputConstraint::Unconstrained,
        log_probability_request: LogProbabilityRequest::Omitted,
        explicit_snapshot_prefix_token_counts: explicit_snapshots,
    };

    let id_a = engine.submit_generation(make_req(prompt_a, vec![16]))??;
    let mut out_a = vec![Vec::new()];
    let mut ended_a = 0_usize;
    step_engine_until_ended(&mut engine, &[id_a], &mut out_a, &mut ended_a, 1)?;

    let id_b_cached = engine.submit_generation(make_req(prompt_b.clone(), Vec::new()))??;
    let mut out_b_cached = vec![Vec::new()];
    let mut ended_b = 0_usize;
    step_engine_until_ended(
        &mut engine,
        &[id_b_cached],
        &mut out_b_cached,
        &mut ended_b,
        1,
    )?;
    LoadedTinyQwen4Backend::close_kernels(engine.into_backend().unload()?)?;

    let LoadedTinyQwen4Backend {
        synthetic: _synth_solo,
        backend: backend_solo,
        ..
    } = LoadedTinyQwen4Backend::load_with_capacity(precision, seed, cap)?;
    let backend_solo = backend_solo.with_max_speculative_draft_tokens(3);
    let mut engine_solo =
        InferenceEngine::<_, LlguidanceTokenConstraint>::new(backend_solo, &engine_plan)?;
    let id_b_solo = engine_solo.submit_generation(make_req(prompt_b, Vec::new()))??;
    let mut out_b_solo = vec![Vec::new()];
    let mut ended_solo = 0_usize;
    step_engine_until_ended(
        &mut engine_solo,
        &[id_b_solo],
        &mut out_b_solo,
        &mut ended_solo,
        1,
    )?;
    LoadedTinyQwen4Backend::close_kernels(engine_solo.into_backend().unload()?)?;

    ensure_eq(
        &out_b_cached.first(),
        &out_b_solo.first(),
        "prefix-cached sequence under bounded MTP KV ring must match cold solo run",
    )?;
    Ok(())
}

#[test]
fn mapped_host_embed_and_dfloat11_corrupt_checkpoint_fails_without_leaking() -> TestResult {
    let dims = tiny_qwen4_dimensions();
    let precision = Qwen4CheckpointPrecision::Nvfp4Mixed;
    let mut cap = LoadedTinyQwen4Backend::tiny_capacity();
    cap.embedding_placement = EmbeddingPlacement::MappedPinnedHost;
    cap.weight_compression = WeightCompression::Dfloat11StaticBf16;
    let vocab = Arc::new(AllowedTokenIdSet::every_token_id_below(
        dims.vocabulary_size,
    ));

    let missing_embed = SyntheticQwen4Checkpoint::build_with_mutation(
        &dims,
        precision,
        0xDF11_E001,
        Some(&SyntheticTensorMutation::Remove {
            name: "model.language_model.embed_tokens.weight",
        }),
    )?;
    let embed_err = Qwen4CudaBackend::load(
        LoadedTinyQwen4Backend::open_kernels()?,
        &missing_embed.checkpoint,
        dims,
        precision,
        cap,
        Arc::clone(&vocab),
    );
    ensure(
        embed_err.is_err(),
        "missing embed_tokens under MappedPinnedHost must fail cleanly",
    )?;
    CudaDevice::verify_only_visible_released()?;

    let wrong_dfloat11_len = SyntheticQwen4Checkpoint::build_with_mutation(
        &dims,
        precision,
        0xDF11_E002,
        Some(&SyntheticTensorMutation::Replace {
            name: "model.language_model.layers.0.linear_attn.out_proj.weight",
            shape: vec![2, 2],
            dtype: &Bf16Dtype,
            bytes: vec![0_u8; 8],
        }),
    )?;
    let dfloat11_err = Qwen4CudaBackend::load(
        LoadedTinyQwen4Backend::open_kernels()?,
        &wrong_dfloat11_len.checkpoint,
        dims,
        precision,
        cap,
        vocab,
    );
    ensure(
        matches!(
            dfloat11_err,
            Err(Qwen4CudaBackendError::CheckpointTensorInvalid { .. })
        ),
        "mismatched DFloat11 static matrix byte count must fail with CheckpointTensorInvalid",
    )?;
    CudaDevice::verify_only_visible_released()?;
    Ok(())
}
