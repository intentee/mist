use std::collections::BTreeSet;
use std::mem;
use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_backend::backend::Backend;
use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_event::CudaEvent;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_logit_sampling_kernels::constants::SAMPLED_LOGIT_RECORD_BYTE_COUNT;
use mist_cuda_logit_sampling_kernels::sampled_logit_row::SampledLogitRow;
use mist_qwen4_checkpoint_schema::constants::MAX_CONTEXT_TOKENS;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_ngram_hash::qwen4_ngram_hash_parameters::Qwen4NgramHashParameters;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::finite_logits_error::FiniteLogitsError;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
use mist_token_sampler::token_logit::TokenLogit;
use mist_token_sampler::token_sampler::TokenSampler;
use mist_token_sampler_top_k_top_p::top_k_top_p_sampler::TopKTopPSampler;

use crate::decode_graph_cache::DecodeGraphCache;
use crate::decode_graph_key::DecodeGraphKey;
use crate::decode_graph_readout_kind::DecodeGraphReadoutKind;
use crate::forward_context::ForwardContext;
use crate::page_byte_slice::PageByteSlice;
use crate::pending_final_round_readout::PendingFinalRoundReadout;
use crate::pending_qwen4_step::PendingQwen4Step;
use crate::pending_readout_kind::PendingReadoutKind;
use crate::piecewise_mixed_graph_cache::PiecewiseMixedGraphCache;
use crate::prepared_round::PreparedRound;
use crate::prepared_step_rounds::PreparedStepRounds;
use crate::qwen4_backend_capacity::Qwen4BackendCapacity;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_device_pools::Qwen4DevicePools;
use crate::qwen4_device_weights::Qwen4DeviceWeights;
use crate::qwen4_host_ple_table::Qwen4HostPleTable;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;
use crate::readout_destination::ReadoutDestination;
use crate::readout_target::ReadoutTarget;
use crate::round_readout_kind::RoundReadoutKind;
use crate::slot_preparation::SlotPreparation;
use crate::slot_resident_state::SlotResidentState;
use crate::snapshot_save_op::SnapshotSaveOp;
use crate::unified_pool_sizing::UnifiedPoolSizing;

const DECODE_GRAPH_POOL_BYTES: u64 = 128 * 1024 * 1024;

fn decode_graph_readout_kind(
    PreparedRound {
        token_count,
        sequence_count,
        conv_chunk_count,
        delta_rule_chunk_count,
        readout_kind,
        readout_row_indices,
        ..
    }: &PreparedRound,
) -> Option<DecodeGraphReadoutKind> {
    let tokens = token_count.get() as usize;
    let is_identity_decode = *token_count == *sequence_count
        && *conv_chunk_count == *token_count
        && *delta_rule_chunk_count == *token_count
        && readout_row_indices.len() == tokens
        && readout_row_indices
            .iter()
            .enumerate()
            .all(|(index, &row)| row as usize == index);
    if !is_identity_decode {
        return None;
    }
    match readout_kind {
        RoundReadoutKind::HighestLogit => Some(DecodeGraphReadoutKind::HighestLogit),
        RoundReadoutKind::GpuSampled => Some(DecodeGraphReadoutKind::GpuSampled),
        RoundReadoutKind::None | RoundReadoutKind::FullLogits => None,
    }
}

fn sample_full_logits_on_cpu(
    logits: Vec<f64>,
    vocabulary_token_ids: &AllowedTokenIdSet,
    allowed_token_mask: Option<&AllowedTokenIdSet>,
    disallowed_token_ids: &BTreeSet<u32>,
    sampling: RowSamplingMode,
    sequence_position: u32,
) -> Result<SampledTokenLogit, Qwen4CudaBackendError> {
    match FiniteLogits::new(logits) {
        Err(FiniteLogitsError::NonFiniteLogit { token_id }) => Ok(SampledTokenLogit::NonFinite {
            lowest_non_finite_token_id: token_id,
        }),
        Err(error) => Err(Qwen4CudaBackendError::InvalidLogits(error)),
        Ok(finite) => {
            let retained = finite.retaining(|token_id| {
                vocabulary_token_ids.contains(token_id)
                    && allowed_token_mask.is_none_or(|mask| mask.contains(token_id))
                    && !disallowed_token_ids.contains(&token_id)
            });
            retained.map_or(
                Ok(SampledTokenLogit::NoAllowedTokenId),
                |allowed| match sampling {
                    RowSamplingMode::Greedy => Ok(SampledTokenLogit::Sampled(allowed.highest())),
                    RowSamplingMode::TopKTopP(spec) => Ok(SampledTokenLogit::Sampled(
                        TopKTopPSampler::from_spec(spec).sample(&allowed, sequence_position),
                    )),
                },
            )
        }
    }
}

fn read_i64_tensor(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    name: &str,
) -> Result<Vec<i64>, Qwen4CudaBackendError> {
    checkpoint
        .tensor(name)
        .and_then(LocatedTensor::read_bytes)
        .map_err(|source| Qwen4CudaBackendError::CheckpointTensorUnreadable {
            name: name.to_owned(),
            source: Box::new(source),
        })
        .and_then(|raw| {
            let (chunks, remainder) = raw.as_chunks::<8>();
            remainder
                .is_empty()
                .then(|| {
                    chunks
                        .iter()
                        .map(|&bytes| i64::from_le_bytes(bytes))
                        .collect()
                })
                .ok_or_else(|| Qwen4CudaBackendError::CheckpointTensorInvalid {
                    name: name.to_owned(),
                    reason: "I64 tensor byte length is not a multiple of 8",
                })
        })
}

fn load_ngram_hash_parameters(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    &Qwen4ModelDimensions {
        ple_layer_index,
        ple_shard_count,
        eos_token_id,
        ..
    }: &Qwen4ModelDimensions,
) -> Result<Qwen4NgramHashParameters, Qwen4CudaBackendError> {
    let ple_prefix = format!("model.language_model.layers.{ple_layer_index}.ple.ple_embedding");
    let first_shard_name = format!("{ple_prefix}.ngram_embedding.shard_0.weight");

    read_i64_tensor(checkpoint, &format!("{ple_prefix}.layer_multipliers")).and_then(
        |multipliers| {
            read_i64_tensor(checkpoint, &format!("{ple_prefix}.ngram_heads_offsets")).and_then(
                |offsets| {
                    read_i64_tensor(checkpoint, &format!("{ple_prefix}.ngram_heads_vocab_sizes"))
                        .and_then(|vocab_sizes| {
                            checkpoint
                                .tensor(&first_shard_name)
                                .map_err(|source| {
                                    Qwen4CudaBackendError::CheckpointTensorUnreadable {
                                        name: first_shard_name.clone(),
                                        source: Box::new(source),
                                    }
                                })
                                .and_then(|LocatedTensor { schema_entry, .. }| {
                                    schema_entry.shape.first().copied().ok_or_else(|| {
                                        Qwen4CudaBackendError::CheckpointTensorInvalid {
                                            name: first_shard_name.clone(),
                                            reason: "PLE shard tensor has empty shape",
                                        }
                                    })
                                })
                                .and_then(|rows_per_shard| {
                                    rows_per_shard
                                        .checked_mul(u64::from(ple_shard_count.get()))
                                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                })
                                .and_then(|total_rows| {
                                    Qwen4NgramHashParameters::from_checkpoint_buffers(
                                        &multipliers,
                                        &offsets,
                                        &vocab_sizes,
                                        eos_token_id,
                                        total_rows,
                                    )
                                    .map_err(Qwen4CudaBackendError::NgramHash)
                                })
                        })
                },
            )
        },
    )
}

fn build_backend_profile(
    &Qwen4BackendCapacity {
        tokens_per_kv_page,
        max_tokens_per_step,
        max_kv_pages_per_sequence,
        max_sequences_per_step,
        recurrent_state_slot_count,
        ..
    }: &Qwen4BackendCapacity,
    weights: &Qwen4DeviceWeights,
    host_ple_table: &Qwen4HostPleTable,
    pools: &Qwen4DevicePools,
) -> BackendProfile {
    let tokens_per_kv_page = NonZeroU64::from(tokens_per_kv_page);
    let step_token_budget = NonZeroU64::from(max_tokens_per_step);
    let weights_and_workspace_bytes = weights
        .byte_count()
        .saturating_add(pools.fixed_device_overhead_bytes());
    let host_pinned_memory_bytes = host_ple_table
        .total_pinned_bytes()
        .saturating_add(pools.pinned_host_bytes());

    BackendProfile {
        tokens_per_kv_page,
        max_kv_pages_per_sequence: u64::from(max_kv_pages_per_sequence.get()),
        step_token_budget,
        batch_row_capacity: u64::from(max_sequences_per_step.get()),
        kv_pages_per_recurrent_state: u64::from(pools.kv_pages_per_recurrent_state.get()),
        memory_footprint: BackendMemoryFootprint {
            weights_and_workspace_bytes,
            graph_pool_bytes: DECODE_GRAPH_POOL_BYTES,
            host_pinned_memory_bytes,
            bytes_per_kv_page: pools.bytes_per_kv_page,
            bytes_per_recurrent_state_slot: 0,
            bytes_per_recurrent_state_snapshot_slot: 0,
            recurrent_state_slot_count: u64::from(recurrent_state_slot_count.get()),
            recurrent_state_snapshot_slot_count: 0,
        },
    }
}

#[derive(Clone, Copy)]
enum RoundGraphPlan {
    Decode(DecodeGraphKey),
    PiecewiseMixed(NonZeroU32),
}

struct StreamBundle {
    compute: CudaStream,
    transfer: CudaStream,
    ple_ready: CudaEvent,
}

impl StreamBundle {
    fn new(device: &CudaDevice) -> Result<Self, Qwen4CudaBackendError> {
        CudaStream::new(device)
            .and_then(|compute| {
                CudaStream::new(device).and_then(|transfer| {
                    CudaEvent::new(device).map(|ple_ready| Self {
                        compute,
                        transfer,
                        ple_ready,
                    })
                })
            })
            .map_err(Qwen4CudaBackendError::CudaDriver)
    }
}

/// Single-model Qwen4 CUDA inference backend with dual-pool device memory and host-pinned PLE n-gram streaming.
///
/// Field declaration order matters for `Drop`: `compute_stream` and `transfer_stream` drop first
/// (synchronizing all queued GPU work on the owning context), then `ple_ready_event`, `decode_graphs`,
/// `pools`, `host_ple_table`, and `weights`, and finally `kernels` (which releases the primary context).
#[derive(Debug)]
pub struct Qwen4CudaBackend {
    compute_stream: CudaStream,
    transfer_stream: CudaStream,
    ple_ready_event: CudaEvent,
    decode_graphs: DecodeGraphCache,
    piecewise_mixed_graphs: PiecewiseMixedGraphCache,
    pools: Qwen4DevicePools,
    host_ple_table: Qwen4HostPleTable,
    weights: Qwen4DeviceWeights,
    ngram_hash: Qwen4NgramHashParameters,
    vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    slot_states: Vec<SlotResidentState>,
    snapshot_prev_two: Vec<[u32; 2]>,
    dimensions: Qwen4ModelDimensions,
    capacity: Qwen4BackendCapacity,
    profile: BackendProfile,
    kernels: KernelFamilies,
}

impl Qwen4CudaBackend {
    /// Loads all Qwen4 weights, host-pinned PLE n-gram shards, and static dual-pool GPU arenas.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendError`] when configuration, checkpoint tensors, PLE shards,
    /// or CUDA allocations/streams fail. On any failure all acquired allocations are freed.
    pub fn load(
        kernels: KernelFamilies,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        dimensions: Qwen4ModelDimensions,
        precision: Qwen4CheckpointPrecision,
        capacity: Qwen4BackendCapacity,
        vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    ) -> Result<Self, Qwen4CudaBackendError> {
        let loaded = dimensions
            .validate()
            .and_then(|()| capacity.validate(&dimensions))
            .and_then(|()| load_ngram_hash_parameters(checkpoint, &dimensions))
            .and_then(|ngram_hash| {
                let device = kernels.device();
                Qwen4HostPleTable::load(
                    device,
                    checkpoint,
                    &dimensions,
                    precision,
                    capacity.max_tokens_per_step.get() as usize,
                )
                .and_then(|host_ple_table| {
                    StreamBundle::new(device).and_then(|streams| {
                        Qwen4DeviceWeights::load_from_checkpoint(
                            device,
                            checkpoint,
                            &dimensions,
                            precision,
                        )
                        .and_then(|weights| {
                            match Qwen4DevicePools::allocate(
                                device,
                                &dimensions,
                                &capacity,
                                precision,
                                &vocabulary_token_ids,
                            ) {
                                Ok(pools) => {
                                    Ok((ngram_hash, streams, host_ple_table, pools, weights))
                                }
                                Err(err) => {
                                    let _: Result<(), Qwen4CudaBackendError> = weights.free(device);
                                    Err(err)
                                }
                            }
                        })
                    })
                })
            });

        loaded.map(|(ngram_hash, streams, host_ple_table, pools, weights)| {
            let profile = build_backend_profile(&capacity, &weights, &host_ple_table, &pools);
            let slot_states = (0..capacity.recurrent_state_slot_count.get())
                .map(|_| SlotResidentState {
                    kv_pages: Vec::with_capacity(capacity.max_kv_pages_per_sequence.get() as usize),
                    recurrent_state_pages: Vec::with_capacity(
                        pools.kv_pages_per_recurrent_state.get() as usize,
                    ),
                    prev_two_tokens: [dimensions.eos_token_id, dimensions.eos_token_id],
                })
                .collect();
            let snapshot_prev_two = vec![
                [dimensions.eos_token_id, dimensions.eos_token_id];
                capacity.kv_page_count.get() as usize
            ];
            let max_graph_batch_size = capacity
                .max_sequences_per_step
                .get()
                .min(capacity.max_tokens_per_step.get())
                .min(capacity.logit_readout_row_capacity.get());
            Self {
                decode_graphs: DecodeGraphCache::with_max_batch_size(max_graph_batch_size),
                piecewise_mixed_graphs: PiecewiseMixedGraphCache::with_max_token_count(
                    capacity.max_tokens_per_step,
                ),
                kernels,
                compute_stream: streams.compute,
                transfer_stream: streams.transfer,
                ple_ready_event: streams.ple_ready,
                weights,
                host_ple_table,
                pools,
                ngram_hash,
                vocabulary_token_ids,
                slot_states,
                snapshot_prev_two,
                dimensions,
                capacity,
                profile,
            }
        })
    }

    /// Derives the maximum deterministic unified-pool serving capacity for `Qwen4-35B-A3B` (`Nvfp4Mixed`) within `memory_budget_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendError::InvalidConfiguration`] when `memory_budget_bytes` cannot fit
    /// model weights, workspace, and at least one active recurrent slot plus one KV page.
    pub fn qwen4_35b_a3b_capacity_for_memory_budget(
        memory_budget_bytes: u64,
    ) -> Result<Qwen4BackendCapacity, Qwen4CudaBackendError> {
        const MAX_ACTIVE_SLOTS: u32 = 128;

        let max_context_pages = u32::try_from(MAX_CONTEXT_TOKENS / 64).unwrap_or(4_096);
        Qwen4DeviceWeights::qwen4_35b_a3b_nvfp4_byte_count().and_then(|weights_bytes| {
            (1..=MAX_ACTIVE_SLOTS)
                .rev()
                .find_map(|active_slots| {
                    let slots = NonZeroU32::MIN.saturating_add(active_slots.saturating_sub(1));
                    Qwen4DevicePools::qwen4_35b_a3b_fixed_overhead_and_page_bytes(slots)
                        .ok()
                        .and_then(
                            |UnifiedPoolSizing {
                                 fixed_overhead_bytes,
                                 page_stride_bytes,
                                 pages_per_recurrent_state,
                             }| {
                                weights_bytes
                                    .checked_add(fixed_overhead_bytes)
                                    .and_then(|sum| sum.checked_add(DECODE_GRAPH_POOL_BYTES))
                                    .and_then(|fixed_total| {
                                        memory_budget_bytes.checked_sub(fixed_total)
                                    })
                                    .and_then(|remaining| remaining.checked_div(page_stride_bytes))
                                    .and_then(|pages| u32::try_from(pages).ok())
                                    .and_then(|kv_page_count| {
                                        active_slots
                                            .checked_mul(pages_per_recurrent_state)
                                            .and_then(|rec| rec.checked_add(active_slots))
                                            .filter(|&min_pages| kv_page_count >= min_pages)
                                            .and_then(|_| {
                                                kv_page_count
                                                    .checked_sub(pages_per_recurrent_state)
                                                    .map(|one_seq| one_seq.min(max_context_pages))
                                            })
                                            .and_then(|one_seq_max_pages| {
                                                NonZeroU32::new(kv_page_count).zip(NonZeroU32::new(
                                                    one_seq_max_pages,
                                                ))
                                            })
                                    })
                                    .map(|(kv_pages, max_seq_pages)| {
                                        Qwen4BackendCapacity::for_qwen4_35b_a3b(
                                            slots,
                                            kv_pages,
                                            max_seq_pages,
                                        )
                                    })
                            },
                        )
                })
                .ok_or(Qwen4CudaBackendError::InvalidConfiguration {
                    reason: "device memory budget cannot fit Qwen4-35B-A3B weights, workspace, and one recurrent slot",
                })
        })
    }

    /// Explicitly frees all device allocations, pinned host allocations, streams, and events, returning `KernelFamilies`.
    ///
    /// # Errors
    ///
    /// Returns the first [`Qwen4CudaBackendError`] encountered while releasing resources.
    pub fn unload(self) -> Result<KernelFamilies, Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let results = [
            self.compute_stream
                .synchronize(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.transfer_stream
                .synchronize(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.decode_graphs.destroy(device),
            self.piecewise_mixed_graphs.destroy(device),
            self.pools.free(device),
            self.host_ple_table.free(device),
            self.weights.free(device),
            self.ple_ready_event
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.transfer_stream
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.compute_stream
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
        ];
        results
            .into_iter()
            .fold(Ok(()), Result::and)
            .map(|()| self.kernels)
    }

    fn decode_full_logit_outputs(
        &self,
        bytes: &[u8],
        readout_destinations: &[ReadoutDestination],
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        let vocab = self.dimensions.vocabulary_size.get() as usize;
        let row_bytes = vocab.saturating_mul(size_of::<f32>());
        bytes
            .chunks_exact(row_bytes)
            .zip(readout_destinations)
            .try_for_each(
                |(
                    row_slice,
                    ReadoutDestination {
                        step_sequence_index,
                        target,
                    },
                )| {
                    let logits: Vec<f64> = row_slice
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&word| f64::from(f32::from_le_bytes(word)))
                        .collect();
                    outputs
                        .get_mut(*step_sequence_index)
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                        .and_then(
                            |SequenceReadoutOutput {
                                 vectors,
                                 highest_vocabulary_logits,
                                 sampled_token_logits,
                             }| match target {
                                ReadoutTarget::FullLogits => {
                                    vectors.push(logits);
                                    Ok(())
                                }
                                ReadoutTarget::HighestLogit => {
                                    HighestLogit::of_logits(logits, |token_id| {
                                        self.vocabulary_token_ids.contains(token_id)
                                    })
                                    .map_err(Qwen4CudaBackendError::InvalidLogits)
                                    .map(|highest| {
                                        highest_vocabulary_logits.push(highest);
                                    })
                                }
                                ReadoutTarget::FilteredHighestLogit {
                                    disallowed_token_ids,
                                } => HighestLogit::of_logits(logits, |token_id| {
                                    self.vocabulary_token_ids.contains(token_id)
                                        && !disallowed_token_ids.contains(&token_id)
                                })
                                .map_err(Qwen4CudaBackendError::InvalidLogits)
                                .map(|highest| {
                                    highest_vocabulary_logits.push(highest);
                                }),
                                ReadoutTarget::SampledToken {
                                    sampling,
                                    allowed_token_mask,
                                    disallowed_token_ids,
                                    sequence_position,
                                } => sample_full_logits_on_cpu(
                                    logits,
                                    &self.vocabulary_token_ids,
                                    allowed_token_mask.as_deref(),
                                    disallowed_token_ids,
                                    *sampling,
                                    *sequence_position,
                                )
                                .map(|sampled| {
                                    sampled_token_logits.push(sampled);
                                }),
                            },
                        )
                },
            )
    }

    fn decode_gpu_sampled_outputs(
        bytes: &[u8],
        readout_destinations: &[ReadoutDestination],
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        SampledLogitRow::decoded_rows(bytes)
            .map_err(Qwen4CudaBackendError::LogitSamplingKernel)
            .and_then(|rows| {
                rows.into_iter().zip(readout_destinations).try_for_each(
                    |(
                        sampled,
                        ReadoutDestination {
                            step_sequence_index,
                            target,
                        },
                    )| {
                        outputs
                            .get_mut(*step_sequence_index)
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            .and_then(
                                |SequenceReadoutOutput {
                                     highest_vocabulary_logits,
                                     sampled_token_logits,
                                     ..
                                 }| match target {
                                    ReadoutTarget::SampledToken { .. } => {
                                        sampled_token_logits.push(sampled);
                                        Ok(())
                                    }
                                    ReadoutTarget::HighestLogit
                                    | ReadoutTarget::FilteredHighestLogit { .. }
                                    | ReadoutTarget::FullLogits => match sampled {
                                        SampledTokenLogit::Sampled(token_logit) => {
                                            highest_vocabulary_logits
                                                .push(HighestLogit::Finite(token_logit));
                                            Ok(())
                                        }
                                        SampledTokenLogit::NonFinite {
                                            lowest_non_finite_token_id,
                                        } => {
                                            highest_vocabulary_logits.push(
                                                HighestLogit::NonFinite {
                                                    lowest_non_finite_token_id,
                                                },
                                            );
                                            Ok(())
                                        }
                                        SampledTokenLogit::NoAllowedTokenId => {
                                            Err(Qwen4CudaBackendError::InvalidStep {
                                                reason: "vocabulary token set contains no allowed token IDs",
                                            })
                                        }
                                    },
                                },
                            )
                    },
                )
            })
    }

    fn decode_highest_logit_outputs(
        bytes: &[u8],
        readout_destinations: &[ReadoutDestination],
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        HighestVocabularyLogitRow::decoded_rows(bytes)
            .map_err(Qwen4CudaBackendError::HighestLogitDecoding)
            .and_then(|rows| {
                rows.into_iter().zip(readout_destinations).try_for_each(
                    |(
                        row,
                        ReadoutDestination {
                            step_sequence_index,
                            ..
                        },
                    )| {
                        let highest = match row {
                            HighestVocabularyLogitRow::Finite { token_id, logit } => {
                                Ok(HighestLogit::Finite(TokenLogit {
                                    token_id,
                                    logit: f64::from(logit),
                                }))
                            }
                            HighestVocabularyLogitRow::NonFinite {
                                lowest_non_finite_token_id,
                            } => Ok(HighestLogit::NonFinite {
                                lowest_non_finite_token_id,
                            }),
                            HighestVocabularyLogitRow::NoVocabularyLogit => {
                                Err(Qwen4CudaBackendError::InvalidStep {
                                    reason: "vocabulary token set contains no allowed token IDs",
                                })
                            }
                        };
                        highest.and_then(|value| {
                            outputs
                                .get_mut(*step_sequence_index)
                                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                .map(
                                    |SequenceReadoutOutput {
                                         highest_vocabulary_logits,
                                         ..
                                     }| {
                                        highest_vocabulary_logits.push(value);
                                    },
                                )
                        })
                    },
                )
            })
    }

    fn enqueue_copy_payload_slices(
        &self,
        slot_region: &CudaDeviceRegion,
        unified_pages: &[u32],
        slices: &[PageByteSlice],
        slot_to_pages: bool,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        slices
            .iter()
            .try_fold(
                0_usize,
                |slot_offset,
                 &PageByteSlice {
                     page_index,
                     offset_in_page,
                     byte_count,
                 }| {
                    unified_pages
                        .get(page_index)
                        .copied()
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                        .and_then(|physical_page| self.pools.unified_page_region(physical_page))
                        .and_then(|page_region| {
                            page_region
                                .sub_region(offset_in_page, byte_count)
                                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                        })
                        .and_then(|page_chunk| {
                            slot_region
                                .sub_region(slot_offset, byte_count)
                                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                                .and_then(|slot_chunk| {
                                    let (source, destination) = if slot_to_pages {
                                        (&slot_chunk, &page_chunk)
                                    } else {
                                        (&page_chunk, &slot_chunk)
                                    };
                                    self.compute_stream
                                        .copy_device_to_device_async(device, source, destination)
                                        .map_err(Qwen4CudaBackendError::CudaDriver)
                                })
                        })
                        .map(|()| slot_offset.saturating_add(byte_count))
                },
            )
            .map(|_| ())
    }

    fn enqueue_copy_persistent_pages(
        &self,
        source_pages: &[u32],
        destination_pages: &[u32],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let persistent_count = self.pools.persistent_page_count;
        source_pages
            .iter()
            .zip(destination_pages.iter())
            .take(persistent_count)
            .try_for_each(|(&src_page, &dst_page)| {
                self.pools
                    .unified_page_region(src_page)
                    .and_then(|src_region| {
                        self.pools
                            .unified_page_region(dst_page)
                            .and_then(|dst_region| {
                                self.compute_stream
                                    .copy_device_to_device_async(device, &src_region, &dst_region)
                                    .map_err(Qwen4CudaBackendError::CudaDriver)
                            })
                    })
            })
    }

    fn enqueue_copy_slot_side_states(
        &self,
        slot: u32,
        snapshot_pages: &[u32],
        slot_to_pages: bool,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ple_slot_bytes = self.pools.ple_slot_bytes;
        let qsa_tail_slot_bytes = self.pools.qsa_tail_slot_bytes;
        self.pools
            .ple_conv_states
            .sub_region(
                (slot as usize).saturating_mul(ple_slot_bytes),
                ple_slot_bytes,
            )
            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
            .and_then(|ple_region| {
                self.enqueue_copy_payload_slices(
                    &ple_region,
                    snapshot_pages,
                    &self.pools.ple_snapshot_slices,
                    slot_to_pages,
                )
            })
            .and_then(|()| {
                self.pools
                    .qsa_tail_states
                    .iter()
                    .zip(self.pools.qsa_tail_snapshot_slices.iter())
                    .try_for_each(|(tail_pool, slices)| {
                        tail_pool
                            .sub_region(
                                (slot as usize).saturating_mul(qsa_tail_slot_bytes),
                                qsa_tail_slot_bytes,
                            )
                            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                            .and_then(|tail_region| {
                                self.enqueue_copy_payload_slices(
                                    &tail_region,
                                    snapshot_pages,
                                    slices,
                                    slot_to_pages,
                                )
                            })
                    })
            })
    }

    fn enqueue_round_compute(
        &mut self,
        round: &mut PreparedRound,
    ) -> Result<Option<PendingFinalRoundReadout>, Qwen4CudaBackendError> {
        let graph_key = decode_graph_readout_kind(round).and_then(|readout_kind| {
            self.decode_graphs
                .bucket_for_batch_size(round.token_count)
                .map(|bucket_size| DecodeGraphKey {
                    readout_kind,
                    bucket_size,
                })
        });
        let graph_plan = if let Some(key) = graph_key {
            if round.pad_for_decode_bucket(
                key.bucket_size,
                self.pools.dummy_active_slot,
                self.pools.dummy_kv_page,
            ) {
                round.preparations.push(SlotPreparation::Zero {
                    slot: self.pools.dummy_active_slot,
                    recurrent_state_pages: self.pools.dummy_recurrent_pages.clone(),
                });
            }
            RoundGraphPlan::Decode(key)
        } else {
            let bucket_tokens = self
                .piecewise_mixed_graphs
                .bucket_for_token_count(round.token_count);
            round.pad_token_ids_for_piecewise_bucket(bucket_tokens);
            RoundGraphPlan::PiecewiseMixed(bucket_tokens)
        };

        let device = self.kernels.device();
        self.pools
            .upload_round_metadata_async(device, &self.compute_stream, round)
            .and_then(|()| self.enqueue_slot_preparations(&round.preparations))
            .and_then(|()| self.enqueue_round_forward_graph(round, graph_plan))
            .and_then(|()| self.enqueue_snapshot_saves(&round.snapshot_saves))
            .and_then(|()| self.enqueue_round_readout_copy(round))
            .inspect_err(|_| {
                let device = self.kernels.device();
                let _: Result<(), CudaDriverError> = self.compute_stream.synchronize(device);
                let _: Result<(), CudaDriverError> = self.transfer_stream.synchronize(device);
            })
    }

    fn enqueue_round_forward_graph(
        &mut self,
        round: &PreparedRound,
        graph_plan: RoundGraphPlan,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ple_fp8_weight_scale = self.host_ple_table.fp8_weight_scale();
        let ple_fp8_staging = self.pools.workspace.ple_fp8_staging;
        let ple_embeddings = self.pools.workspace.ple_embeddings;
        let compute_token_count = match graph_plan {
            RoundGraphPlan::Decode(_) => round.token_count,
            RoundGraphPlan::PiecewiseMixed(bucket_tokens) => bucket_tokens,
        };
        let forward_ctx = ForwardContext {
            kernels: &self.kernels,
            stream: &self.compute_stream,
            ple_fp8_weight_scale,
            dimensions: &self.dimensions,
            capacity: &self.capacity,
            weights: &self.weights,
            pools: &self.pools,
            vocabulary_token_bits: self.pools.vocabulary_token_bits,
            round,
            compute_token_count,
        };
        let host_ple_table = &mut self.host_ple_table;
        let transfer_stream = &self.transfer_stream;
        let compute_stream = &self.compute_stream;
        let ple_ready_event = &self.ple_ready_event;
        let mut gather_and_wait_ple = || {
            host_ple_table
                .gather_and_enqueue_h2d(
                    device,
                    transfer_stream,
                    ple_ready_event,
                    &ple_fp8_staging,
                    &ple_embeddings,
                    &round.ple_row_ids,
                )
                .and_then(|()| {
                    compute_stream
                        .wait_event(device, ple_ready_event)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                })
        };
        match graph_plan {
            RoundGraphPlan::Decode(key) => self.decode_graphs.launch_pre_post_ple_or_capture(
                device,
                &self.compute_stream,
                key,
                || forward_ctx.enqueue_pre_ple(),
                gather_and_wait_ple,
                || forward_ctx.enqueue_post_ple(),
            ),
            RoundGraphPlan::PiecewiseMixed(bucket_tokens) => {
                let segment_count = self.weights.layers.len().saturating_add(2);
                self.piecewise_mixed_graphs.execute_or_capture(
                    device,
                    &self.compute_stream,
                    bucket_tokens,
                    segment_count,
                    |piece| forward_ctx.enqueue_piecewise_forward(piece, &mut gather_and_wait_ple),
                )
            }
        }
    }

    fn enqueue_round_readout_copy(
        &mut self,
        PreparedRound {
            readout_kind,
            readout_destinations,
            ..
        }: &mut PreparedRound,
    ) -> Result<Option<PendingFinalRoundReadout>, Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let readout_offset = self.pools.pinned_readout_offset_bytes;
        let row_count = readout_destinations.len();

        let (pending_kind, source_region, byte_count) = match *readout_kind {
            RoundReadoutKind::None => return Ok(None),
            RoundReadoutKind::HighestLogit => (
                PendingReadoutKind::HighestLogit,
                self.pools.workspace.highest_logits,
                row_count.saturating_mul(HighestVocabularyLogitRow::row_byte_count()),
            ),
            RoundReadoutKind::GpuSampled => (
                PendingReadoutKind::GpuSampled,
                self.pools.workspace.sampled_logit_records,
                row_count.saturating_mul(SAMPLED_LOGIT_RECORD_BYTE_COUNT),
            ),
            RoundReadoutKind::FullLogits => (
                PendingReadoutKind::FullLogits,
                self.pools.workspace.logits_f32,
                row_count
                    .saturating_mul(self.dimensions.vocabulary_size.get() as usize)
                    .saturating_mul(size_of::<f32>()),
            ),
        };

        self.compute_stream
            .copy_device_to_pinned_host_async(
                device,
                &source_region,
                0,
                &mut self.pools.pinned_host_staging,
                readout_offset,
                byte_count,
            )
            .map_err(Qwen4CudaBackendError::CudaDriver)
            .map(|()| {
                Some(PendingFinalRoundReadout {
                    readout_kind: pending_kind,
                    readout_destinations: mem::take(readout_destinations),
                    byte_count,
                })
            })
    }

    fn enqueue_slot_preparations(
        &self,
        preparations: &[SlotPreparation],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ple_slot_bytes = self.pools.ple_slot_bytes;
        let qsa_tail_slot_bytes = self.pools.qsa_tail_slot_bytes;
        let persistent_count = self.pools.persistent_page_count;

        preparations.iter().try_for_each(|prep| match prep {
            SlotPreparation::Zero {
                slot,
                recurrent_state_pages,
            } => recurrent_state_pages
                .iter()
                .take(persistent_count)
                .try_for_each(|&page_id| {
                    self.pools
                        .unified_page_region(page_id)
                        .and_then(|page_region| {
                            self.compute_stream
                                .zero_memory_async(device, &page_region)
                                .map_err(Qwen4CudaBackendError::CudaDriver)
                        })
                })
                .and_then(|()| {
                    self.pools
                        .ple_conv_states
                        .sub_region(
                            (*slot as usize).saturating_mul(ple_slot_bytes),
                            ple_slot_bytes,
                        )
                        .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                        .and_then(|ple_region| {
                            self.compute_stream
                                .zero_memory_async(device, &ple_region)
                                .map_err(Qwen4CudaBackendError::CudaDriver)
                        })
                })
                .and_then(|()| {
                    self.pools.qsa_tail_states.iter().try_for_each(|tail_pool| {
                        tail_pool
                            .sub_region(
                                (*slot as usize).saturating_mul(qsa_tail_slot_bytes),
                                qsa_tail_slot_bytes,
                            )
                            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                            .and_then(|tail_region| {
                                self.compute_stream
                                    .zero_memory_async(device, &tail_region)
                                    .map_err(Qwen4CudaBackendError::CudaDriver)
                            })
                    })
                }),
            SlotPreparation::CopyFromSnapshot {
                destination_slot,
                destination_pages,
                snapshot_pages,
            } => self
                .enqueue_copy_persistent_pages(snapshot_pages, destination_pages)
                .and_then(|()| {
                    self.enqueue_copy_slot_side_states(*destination_slot, snapshot_pages, false)
                }),
        })
    }

    fn enqueue_snapshot_saves(
        &self,
        saves: &[SnapshotSaveOp],
    ) -> Result<(), Qwen4CudaBackendError> {
        saves.iter().try_for_each(
            |SnapshotSaveOp {
                 source_slot,
                 source_pages,
                 snapshot_pages,
             }| {
                self.enqueue_copy_persistent_pages(source_pages, snapshot_pages)
                    .and_then(|()| {
                        self.enqueue_copy_slot_side_states(*source_slot, snapshot_pages, true)
                    })
            },
        )
    }

    fn finish_round_readout(
        &self,
        pending_readout: Option<PendingFinalRoundReadout>,
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        self.compute_stream
            .synchronize(device)
            .map_err(Qwen4CudaBackendError::CudaDriver)
            .and_then(|()| match pending_readout {
                None => Ok(()),
                Some(PendingFinalRoundReadout {
                    readout_kind,
                    readout_destinations,
                    byte_count,
                }) => {
                    let readout_offset = self.pools.pinned_readout_offset_bytes;
                    self.pools
                        .pinned_host_staging
                        .as_slice()
                        .get(readout_offset..readout_offset.saturating_add(byte_count))
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                        .and_then(|bytes| match readout_kind {
                            PendingReadoutKind::HighestLogit => Self::decode_highest_logit_outputs(
                                bytes,
                                &readout_destinations,
                                outputs,
                            ),
                            PendingReadoutKind::GpuSampled => Self::decode_gpu_sampled_outputs(
                                bytes,
                                &readout_destinations,
                                outputs,
                            ),
                            PendingReadoutKind::FullLogits => self.decode_full_logit_outputs(
                                bytes,
                                &readout_destinations,
                                outputs,
                            ),
                        })
                }
            })
            .inspect_err(|_| {
                let _: Result<(), CudaDriverError> = self.transfer_stream.synchronize(device);
            })
    }
}

impl Backend for Qwen4CudaBackend {
    type Error = Qwen4CudaBackendError;
    type PendingStep = PendingQwen4Step;

    fn complete_step(
        &mut self,
        PendingQwen4Step {
            mut outputs,
            final_readout,
        }: Self::PendingStep,
    ) -> Result<BackendStepOutput, Self::Error> {
        self.finish_round_readout(final_readout, &mut outputs)
            .map(|()| BackendStepOutput { sequences: outputs })
    }

    fn embedding_row_count(&self) -> u32 {
        self.dimensions.vocabulary_size.get()
    }

    fn enqueue_step(&mut self, step: &BackendStep) -> Result<Self::PendingStep, Self::Error> {
        PreparedStepRounds::plan(
            step,
            &self.dimensions,
            &self.capacity,
            self.pools.kv_pages_per_recurrent_state.get() as usize,
            &self.ngram_hash,
            &mut self.slot_states,
            &mut self.snapshot_prev_two,
        )
        .and_then(|PreparedStepRounds { mut rounds }| {
            let mut outputs: Vec<SequenceReadoutOutput> = step
                .sequences
                .iter()
                .map(|_| SequenceReadoutOutput {
                    vectors: Vec::new(),
                    highest_vocabulary_logits: Vec::new(),
                    sampled_token_logits: Vec::new(),
                })
                .collect();
            let last_round = rounds.pop();
            rounds
                .into_iter()
                .try_for_each(|mut round| {
                    self.enqueue_round_compute(&mut round)
                        .and_then(|pending| self.finish_round_readout(pending, &mut outputs))
                })
                .and_then(|()| {
                    last_round.map_or(Ok(None), |mut round| self.enqueue_round_compute(&mut round))
                })
                .map(|final_readout| PendingQwen4Step {
                    outputs,
                    final_readout,
                })
        })
    }

    fn profile(&self) -> BackendProfile {
        self.profile
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
        &self.vocabulary_token_ids
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroU32;
    use std::sync::Arc;

    use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
    use mist_backend::sequence_readout_output::SequenceReadoutOutput;
    use mist_token_sampler::highest_logit::HighestLogit;
    use mist_token_sampler::row_sampling_mode::RowSamplingMode;
    use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
    use mist_token_sampler::token_logit::TokenLogit;
    use mist_token_sampler::top_k_top_p_spec::TopKTopPSpec;

    use super::DECODE_GRAPH_POOL_BYTES;
    use super::Qwen4CudaBackend;
    use super::sample_full_logits_on_cpu;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
    use crate::qwen4_device_pools::Qwen4DevicePools;
    use crate::qwen4_device_weights::Qwen4DeviceWeights;
    use crate::qwen4_model_dimensions::Qwen4ModelDimensions;
    use crate::readout_destination::ReadoutDestination;
    use crate::readout_target::ReadoutTarget;
    use crate::unified_pool_sizing::UnifiedPoolSizing;

    #[test]
    fn cpu_fallback_sampler_handles_finite_non_finite_and_empty_masks() {
        let vocab = AllowedTokenIdSet::every_token_id_below(NonZeroU32::new(4).unwrap());
        let empty = BTreeSet::new();
        assert!(matches!(
            sample_full_logits_on_cpu(
                vec![0.0, f64::NAN, 1.0, 2.0],
                &vocab,
                None,
                &empty,
                RowSamplingMode::Greedy,
                0,
            ),
            Ok(SampledTokenLogit::NonFinite {
                lowest_non_finite_token_id: 1,
            })
        ));
        assert!(matches!(
            sample_full_logits_on_cpu(Vec::new(), &vocab, None, &empty, RowSamplingMode::Greedy, 0,),
            Err(Qwen4CudaBackendError::InvalidLogits(_))
        ));
        let empty_mask = AllowedTokenIdSet { bit_words: vec![0] };
        assert_eq!(
            sample_full_logits_on_cpu(
                vec![1.0, 2.0, 3.0, 4.0],
                &vocab,
                Some(&empty_mask),
                &empty,
                RowSamplingMode::Greedy,
                0,
            )
            .unwrap(),
            SampledTokenLogit::NoAllowedTokenId
        );
        assert_eq!(
            sample_full_logits_on_cpu(
                vec![0.1, 3.0, 2.5, 0.2],
                &vocab,
                None,
                &empty,
                RowSamplingMode::Greedy,
                5,
            )
            .unwrap(),
            SampledTokenLogit::Sampled(TokenLogit {
                token_id: 1,
                logit: 3.0,
            })
        );
        let spec = TopKTopPSpec::new(0.8, NonZeroU32::new(2).unwrap(), 0.9, 42).unwrap();
        assert!(matches!(
            sample_full_logits_on_cpu(
                vec![0.1, 3.0, 2.5, 0.2],
                &vocab,
                None,
                &empty,
                RowSamplingMode::TopKTopP(spec),
                5,
            )
            .unwrap(),
            SampledTokenLogit::Sampled(TokenLogit {
                token_id: 1 | 2,
                ..
            })
        ));
    }

    #[test]
    fn gpu_sampled_decoder_maps_non_finite_and_empty_highest_logit_targets() {
        let encode_record = |status: u32, token_id: u32, logit: f32| -> [u8; 16] {
            let mut bytes = [0_u8; 16];
            bytes[0..4].copy_from_slice(&status.to_le_bytes());
            bytes[4..8].copy_from_slice(&token_id.to_le_bytes());
            bytes[8..12].copy_from_slice(&logit.to_bits().to_le_bytes());
            bytes
        };
        let mut non_finite_out = vec![SequenceReadoutOutput {
            vectors: Vec::new(),
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits: Vec::new(),
        }];
        Qwen4CudaBackend::decode_gpu_sampled_outputs(
            &encode_record(1, 2, 0.0),
            &[ReadoutDestination {
                step_sequence_index: 0,
                target: ReadoutTarget::HighestLogit,
            }],
            &mut non_finite_out,
        )
        .unwrap();
        assert_eq!(
            non_finite_out.first().unwrap().highest_vocabulary_logits,
            vec![HighestLogit::NonFinite {
                lowest_non_finite_token_id: 2,
            }]
        );

        let mut no_allowed_out = vec![SequenceReadoutOutput {
            vectors: Vec::new(),
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits: Vec::new(),
        }];
        let err = Qwen4CudaBackend::decode_gpu_sampled_outputs(
            &encode_record(2, 0, 0.0),
            &[ReadoutDestination {
                step_sequence_index: 0,
                target: ReadoutTarget::FilteredHighestLogit {
                    disallowed_token_ids: Arc::new(BTreeSet::from([0, 1, 2, 3])),
                },
            }],
            &mut no_allowed_out,
        );
        assert!(matches!(
            err,
            Err(Qwen4CudaBackendError::InvalidStep { .. })
        ));
    }

    #[test]
    fn rtx_5090_budget_derives_valid_qwen4_35b_capacity_within_budget() {
        let rtx_5090_budget = 32_749_125_632_u64;
        let capacity =
            Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget(rtx_5090_budget).unwrap();
        let dims = Qwen4ModelDimensions::qwen4_35b_a3b();
        let weights_bytes = Qwen4DeviceWeights::qwen4_35b_a3b_nvfp4_byte_count().unwrap();
        let UnifiedPoolSizing {
            fixed_overhead_bytes,
            page_stride_bytes,
            ..
        } = Qwen4DevicePools::qwen4_35b_a3b_fixed_overhead_and_page_bytes(
            capacity.recurrent_state_slot_count,
        )
        .unwrap();
        let pools_bytes = fixed_overhead_bytes.saturating_add(
            u64::from(capacity.kv_page_count.get()).saturating_mul(page_stride_bytes),
        );
        let total = weights_bytes
            .saturating_add(pools_bytes)
            .saturating_add(DECODE_GRAPH_POOL_BYTES);

        assert!(capacity.validate(&dims).is_ok());
        assert!(capacity.recurrent_state_slot_count.get() >= 64);
        assert!(total <= rtx_5090_budget);
    }

    #[test]
    fn tiny_budget_is_rejected_for_qwen4_35b() {
        assert!(matches!(
            Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget(1),
            Err(Qwen4CudaBackendError::InvalidConfiguration { .. })
        ));
    }
}
