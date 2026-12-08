use std::collections::BTreeMap;
use std::iter;
use std::mem;
use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;

use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernels::chunked_logit_projection::ChunkedLogitProjection;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::forward_pass_counts::ForwardPassCounts;
use mist_cuda_kernels::readout_gather_counts::ReadoutGatherCounts;
use mist_cuda_kernels::readout_program_counts::ReadoutProgramCounts;
use mist_cuda_memory_layout::cuda_cache_capacity::CudaCacheCapacity;
use mist_cuda_memory_layout::cuda_logit_regions::CudaLogitRegions;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_recurrent_state_fragment_placement::CudaRecurrentStateFragmentPlacement;
use mist_cuda_memory_layout::cuda_step_metadata_regions::CudaStepMetadataRegions;
use mist_cuda_memory_layout::region_copy::RegionCopy;
use mist_cuda_memory_layout::weight_upload::WeightUpload;
use mist_cuda_step_plan::cuda_sequence_slot_tables::CudaSequenceSlotTables;
use mist_cuda_step_plan::cuda_sequence_slots::CudaSequenceSlots;
use mist_cuda_step_plan::delta_rule_chunking::DeltaRuleChunking;
use mist_cuda_step_plan::planned_sequence::PlannedSequence;
use mist_cuda_step_plan::readout_key::ReadoutKey;
use mist_cuda_step_plan::readout_kind::ReadoutKind;
use mist_cuda_step_plan::readout_request::ReadoutRequest;
use mist_cuda_step_plan::round_batch::RoundBatch;
use mist_cuda_step_plan::round_metadata::RoundMetadata;
use mist_cuda_step_plan::round_readout::RoundReadout;
use mist_cuda_step_plan::round_segment::RoundSegment;
use mist_cuda_step_plan::sequence_segment::SequenceSegment;
use mist_cuda_step_plan::step_plan::StepPlan;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_highest_vocabulary_logit_row::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::token_logit::TokenLogit;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;

use crate::arena_bound_cuda_backend_state::ArenaBoundCudaBackendState;
use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_backend_parts::CudaBackendParts;
use crate::cuda_backend_step_capacity::CudaBackendStepCapacity;
use crate::cuda_fixed_memory::CudaFixedMemory;
use crate::cuda_hidden_state_readout_launches::CudaHiddenStateReadoutLaunches;
use crate::cuda_kernels_and_arena::CudaKernelsAndArena;
use crate::cuda_logit_projection::CudaLogitProjection;
use crate::cuda_readout_program_launches::CudaReadoutProgramLaunches;
use crate::cuda_readout_row_sizes::CudaReadoutRowSizes;
use crate::cuda_returned_readout_plane::CudaReturnedReadoutPlane;
use crate::cuda_round_launches::CudaRoundLaunches;
use crate::reserved_cuda_backend::ReservedCudaBackend;
use crate::step_metadata_region_write::StepMetadataRegionWrite;

#[derive(Debug)]
pub struct CudaBackend {
    kernels: CudaKernels,
    arena: CudaDeviceAllocation,
    memory: CudaMemoryLayout,
    cache_capacity: CudaCacheCapacity,
    profile: BackendProfile,
    readout_row_sizes: CudaReadoutRowSizes,
    sequence_slots: CudaSequenceSlots,
    step_capacity: CudaBackendStepCapacity,
    forward_pass_purpose: CudaForwardPassPurpose,
    round_launches: CudaRoundLaunches,
    vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    step_metadata_bytes: Vec<u8>,
    delta_rule_chunking: DeltaRuleChunking,
}

impl CudaBackend {
    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of a KV page pool that cannot be placed, of laid-out memory past the reservation or a reservation past 64 bits, of weights that cannot be read, encoded or uploaded, of vocabulary token bits that cannot be uploaded, of device memory that cannot be cleared, of readout row sizes or sequence-slot tables past their index widths or regions, of a readout program whose instruction projects the final hidden states, reads a plane no earlier instruction wrote or has widths or a chunk capacity past usize, or of round launches that cannot be built: kernel launches whose arguments are invalid at the capacity, calibration statistics at a mixture-of-experts layer or at an NVFP4 down projection's input, decay input rows not carved after the beta input rows, or a decoder with delta-net layers whose per-sequence recurrent state fragment count is zero or past 32 bits.
    pub fn load(
        reserved_backend: ReservedCudaBackend,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        cache_capacity: CudaCacheCapacity,
        vocabulary_token_ids: Arc<AllowedTokenIdSet>,
        weight_upload_encoder: &mut WeightUploadEncoder,
    ) -> Result<Self, CudaBackendError> {
        let ReservedCudaBackend {
            kernels,
            arena,
            fixed_memory:
                CudaFixedMemory {
                    fixed_layout,
                    step_capacity,
                    profile,
                    forward_pass_purpose,
                },
        } = reserved_backend;
        fixed_layout
            .place_kv_page_pool(cache_capacity)
            .map_err(CudaBackendError::DeviceMemoryNotLaidOut)
            .and_then(|memory| {
                let laid_out_byte_count = memory
                    .end_device_pointer
                    .saturating_sub(arena.device_pointer);

                u64::try_from(arena.byte_count)
                    .map_err(CudaBackendError::ArenaByteCountExceedsU64)
                    .and_then(|reserved_byte_count| {
                        (laid_out_byte_count <= reserved_byte_count)
                            .then_some(memory)
                            .ok_or(CudaBackendError::LaidOutMemoryExceedsReservation {
                                laid_out_byte_count,
                                reserved_byte_count,
                            })
                    })
            })
            .and_then(|memory| {
                Self::prepare_device_memory(
                    &kernels,
                    checkpoint,
                    &memory,
                    &vocabulary_token_ids,
                    weight_upload_encoder,
                )
                .map(|()| memory)
            })
            .and_then(|memory| {
                CudaReadoutRowSizes::of_embedding_layout(&memory.embedding.layout).and_then(
                    |readout_row_sizes| {
                        CudaSequenceSlots::of_memory_layout(&memory, &step_capacity.device)
                            .map_err(CudaBackendError::SequenceSlotsNotLaidOut)
                            .and_then(|sequence_slots| {
                                CudaRoundLaunches::of_memory_layout(
                                    &memory,
                                    &step_capacity.device,
                                    &forward_pass_purpose,
                                )
                                .map(|round_launches| Self {
                                    kernels,
                                    arena,
                                    delta_rule_chunking: DeltaRuleChunking::of_decoder_stack(
                                        &memory.layers,
                                    ),
                                    step_metadata_bytes: vec![
                                        0;
                                        memory
                                            .workspace
                                            .metadata
                                            .span
                                            .byte_count
                                    ],
                                    memory,
                                    cache_capacity,
                                    profile,
                                    readout_row_sizes,
                                    sequence_slots,
                                    step_capacity,
                                    forward_pass_purpose,
                                    round_launches,
                                    vocabulary_token_ids,
                                })
                            })
                    },
                )
            })
    }

    /// # Errors
    ///
    /// Returns [`CudaBackendError::ArenaNotWhereBackendStateWasLaidOut`] when the arena starts elsewhere than the arena the backend state was laid out in, or the [`CudaBackendError`] of weights that cannot be read, encoded or uploaded, of vocabulary token bits that cannot be uploaded or of device memory that cannot be cleared.
    pub fn reloaded(
        CudaBackendParts {
            state:
                ArenaBoundCudaBackendState {
                    arena_device_pointer,
                    memory,
                    cache_capacity,
                    profile,
                    readout_row_sizes,
                    sequence_slots,
                    step_capacity,
                    forward_pass_purpose,
                    round_launches,
                    vocabulary_token_ids,
                    step_metadata_bytes,
                    delta_rule_chunking,
                },
            kernels_and_arena: CudaKernelsAndArena { kernels, arena },
        }: CudaBackendParts,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        weight_upload_encoder: &mut WeightUploadEncoder,
    ) -> Result<Self, CudaBackendError> {
        (arena.device_pointer == arena_device_pointer)
            .then_some(())
            .ok_or(CudaBackendError::ArenaNotWhereBackendStateWasLaidOut {
                arena_device_pointer: arena.device_pointer,
                backend_state_arena_device_pointer: arena_device_pointer,
            })
            .and_then(|()| {
                Self::prepare_device_memory(
                    &kernels,
                    checkpoint,
                    &memory,
                    &vocabulary_token_ids,
                    weight_upload_encoder,
                )
            })
            .map(|()| Self {
                kernels,
                arena,
                memory,
                cache_capacity,
                profile,
                readout_row_sizes,
                sequence_slots,
                step_capacity,
                forward_pass_purpose,
                round_launches,
                vocabulary_token_ids,
                step_metadata_bytes,
                delta_rule_chunking,
            })
    }

    /// # Errors
    ///
    /// Returns [`CudaBackendError::ForwardPassPurposeNeedsOtherLayoutScope`] when the purpose needs another memory layout than the loaded one, or the [`CudaBackendError`] of a forward pass the purpose cannot be built for: kernel launches whose arguments are invalid at the capacity, calibration statistics at a mixture-of-experts layer or at an NVFP4 down projection's input, decay input rows not carved after the beta input rows, or a decoder with delta-net layers whose per-sequence recurrent state fragment count is zero or past 32 bits.
    pub fn repurposed_with_rebuilt_forward_pass_launches(
        self,
        forward_pass_purpose: CudaForwardPassPurpose,
    ) -> Result<Self, CudaBackendError> {
        let loaded_layout_scope = self.forward_pass_purpose.layout_scope();
        let needed_layout_scope = forward_pass_purpose.layout_scope();

        if needed_layout_scope != loaded_layout_scope {
            return Err(CudaBackendError::ForwardPassPurposeNeedsOtherLayoutScope {
                loaded_layout_scope,
                needed_layout_scope,
            });
        }

        self.round_launches
            .with_forward_pass_of_purpose(
                &self.memory,
                &self.step_capacity.device,
                &forward_pass_purpose,
            )
            .map(|round_launches| Self {
                forward_pass_purpose,
                round_launches,
                ..self
            })
    }

    #[must_use]
    pub fn repurposed_with_round_launches(
        self,
        forward_pass_purpose: CudaForwardPassPurpose,
        round_launches: CudaRoundLaunches,
    ) -> Self {
        Self {
            forward_pass_purpose,
            round_launches,
            ..self
        }
    }

    /// # Errors
    ///
    /// Returns [`CudaBackendError::CapacityPlanWithoutKvPages`] or [`CudaBackendError::CapacityPlanKvPagesExceedU32`] when the plan's KV pages are none or more than the device layout addresses.
    pub fn cache_capacity_of_plan(
        &CapacityPlan { kv_page_count, .. }: &CapacityPlan,
    ) -> Result<CudaCacheCapacity, CudaBackendError> {
        NonZeroU64::new(kv_page_count)
            .ok_or(CudaBackendError::CapacityPlanWithoutKvPages)
            .and_then(|kv_page_count| {
                NonZeroU32::try_from(kv_page_count)
                    .map_err(CudaBackendError::CapacityPlanKvPagesExceedU32)
            })
            .map(|kv_pages| CudaCacheCapacity { kv_pages })
    }

    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of an arena the device does not free, of kernels that cannot be unloaded, or of a device that cannot be closed.
    pub fn close(self) -> Result<(), CudaBackendError> {
        self.unload().and_then(|kernels| {
            kernels
                .unload()
                .map_err(CudaBackendError::KernelsNotUnloaded)
                .and_then(|device| device.close().map_err(CudaBackendError::DeviceNotClosed))
        })
    }

    #[must_use]
    pub const fn forward_pass_purpose(&self) -> CudaForwardPassPurpose {
        self.forward_pass_purpose
    }

    #[must_use]
    pub fn into_kernels_and_arena(self) -> CudaKernelsAndArena {
        let Self { kernels, arena, .. } = self;

        CudaKernelsAndArena { kernels, arena }
    }

    #[must_use]
    pub fn into_parts(self) -> CudaBackendParts {
        let Self {
            kernels,
            arena,
            memory,
            cache_capacity,
            profile,
            readout_row_sizes,
            sequence_slots,
            step_capacity,
            forward_pass_purpose,
            round_launches,
            vocabulary_token_ids,
            step_metadata_bytes,
            delta_rule_chunking,
        } = self;

        CudaBackendParts {
            state: ArenaBoundCudaBackendState {
                arena_device_pointer: arena.device_pointer,
                memory,
                cache_capacity,
                profile,
                readout_row_sizes,
                sequence_slots,
                step_capacity,
                forward_pass_purpose,
                round_launches,
                vocabulary_token_ids,
                step_metadata_bytes,
                delta_rule_chunking,
            },
            kernels_and_arena: CudaKernelsAndArena { kernels, arena },
        }
    }

    #[must_use]
    pub const fn round_launches(&self) -> &CudaRoundLaunches {
        &self.round_launches
    }

    /// # Errors
    ///
    /// Returns the [`CudaBackendError`] of an arena the device does not free.
    pub fn unload(self) -> Result<CudaKernels, CudaBackendError> {
        let CudaKernelsAndArena { kernels, arena } = self.into_kernels_and_arena();

        kernels
            .device()
            .free_memory(arena)
            .map_err(CudaBackendError::ArenaNotFreed)
            .map(|()| kernels)
    }

    fn copy_kv_pages(
        &self,
        source_kv_pages: &[u32],
        destination_kv_pages: &[u32],
    ) -> Result<(), CudaBackendError> {
        source_kv_pages
            .iter()
            .zip(destination_kv_pages)
            .try_for_each(|(&source_kv_page, &destination_kv_page)| {
                self.kv_page_region(source_kv_page).and_then(|source| {
                    self.kv_page_region(destination_kv_page)
                        .and_then(|destination| {
                            self.kernels
                                .device()
                                .copy_within_device(&source, &destination)
                                .map_err(CudaBackendError::StateNotCopied)
                        })
                })
            })
    }

    fn downloaded(
        &self,
        region: &CudaDeviceRegion,
        byte_offset: usize,
        byte_count: usize,
        dtype: &dyn Dtype,
    ) -> Result<Vec<f64>, CudaBackendError> {
        self.downloaded_bytes(region, byte_offset, byte_count)
            .and_then(|bytes| {
                dtype
                    .decode_to_f64(&bytes)
                    .ok_or(CudaBackendError::ReadoutBytesNotDecodable)
            })
    }

    fn downloaded_bytes(
        &self,
        region: &CudaDeviceRegion,
        byte_offset: usize,
        byte_count: usize,
    ) -> Result<Vec<u8>, CudaBackendError> {
        let mut bytes = vec![0_u8; byte_count];

        self.kernels
            .await_queued_kernels()
            .map_err(CudaBackendError::WorkQueuedBeforeReadoutDownloadNotCompleted)
            .and_then(|()| {
                self.kernels
                    .device()
                    .copy_from_device(region, byte_offset, &mut bytes)
                    .map_err(CudaBackendError::ReadoutNotRead)
            })
            .map(|()| bytes)
    }

    fn execute(
        &self,
        plan: &StepPlan<'_>,
        step_metadata_bytes: &mut [u8],
    ) -> Result<BackendStepOutput, CudaBackendError> {
        let mut readouts = BTreeMap::new();
        let mut highest_readouts = BTreeMap::new();

        plan.sequences
            .iter()
            .try_for_each(|planned| {
                self.upload_assigned_sequence_pages(planned)
                    .and_then(|()| self.prepare_state(planned))
            })
            .and_then(|()| {
                (0..plan.round_count()).try_for_each(|round_index| {
                    RoundBatch::new(
                        plan,
                        round_index,
                        self.step_capacity.host.attention_key_split_record_capacity,
                    )
                    .map_err(CudaBackendError::RoundBatchNotBuilt)
                    .and_then(|round| {
                        self.upload_metadata(&round, step_metadata_bytes)
                            .and_then(|()| {
                                self.round_launches
                                    .forward_pass
                                    .enqueue_all(
                                        &self.kernels,
                                        ForwardPassCounts {
                                            tokens: round.token_count,
                                            sequences: round.sequence_count,
                                            attention_query_tiles: round.attention_query_tile_count,
                                            delta_rule_chunks: round.delta_rule_chunk_count,
                                            convolution_token_chunks: round
                                                .convolution_token_chunk_count,
                                            attention_key_split_thread_blocks_per_token: round
                                                .attention_key_split_thread_blocks_per_token,
                                        },
                                    )
                                    .map_err(CudaBackendError::ForwardPassNotEnqueued)
                            })
                            .and_then(|()| {
                                self.read_out(&round, &mut readouts, &mut highest_readouts)
                            })
                            .and_then(|()| self.save_round_snapshots(&round))
                            .and_then(|()| {
                                self.kernels
                                    .await_queued_kernels()
                                    .map_err(CudaBackendError::RoundWorkNotCompleted)
                            })
                    })
                })
            })
            .and_then(|()| {
                plan.sequences
                    .iter()
                    .enumerate()
                    .map(
                        |(
                            sequence_index,
                            PlannedSequence {
                                readout_requests, ..
                            },
                        )| {
                            readout_requests.iter().enumerate().try_fold(
                                SequenceReadoutOutput {
                                    vectors: Vec::new(),
                                    highest_vocabulary_logits: Vec::new(),
                                },
                                |mut output, (request_index, &ReadoutRequest { kind, .. })| {
                                    let key = ReadoutKey {
                                        sequence_index,
                                        request_index,
                                    };
                                    let not_produced = CudaBackendError::ReadoutNotProduced {
                                        sequence_index,
                                        request_index,
                                    };

                                    match kind {
                                        ReadoutKind::HighestVocabularyLogit => highest_readouts
                                            .remove(&key)
                                            .ok_or(not_produced)
                                            .map(|highest_vocabulary_logit| {
                                                output
                                                    .highest_vocabulary_logits
                                                    .push(highest_vocabulary_logit);

                                                output
                                            }),
                                        ReadoutKind::FinalHiddenState | ReadoutKind::Logits => {
                                            readouts.remove(&key).ok_or(not_produced).map(
                                                |vector| {
                                                    output.vectors.push(vector);

                                                    output
                                                },
                                            )
                                        }
                                    }
                                },
                            )
                        },
                    )
                    .collect::<Result<Vec<SequenceReadoutOutput>, CudaBackendError>>()
            })
            .map(|sequences| BackendStepOutput { sequences })
    }

    fn highest_logit(
        ReadoutKey {
            sequence_index,
            request_index,
        }: ReadoutKey,
        highest_row: HighestVocabularyLogitRow,
    ) -> Result<HighestLogit, CudaBackendError> {
        match highest_row {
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
                Err(CudaBackendError::RowHoldingNoVocabularyLogit {
                    sequence_index,
                    request_index,
                })
            }
        }
    }

    fn insert_rows(
        readouts: &mut BTreeMap<ReadoutKey, Vec<f64>>,
        round_readouts: &[RoundReadout],
        values: &[f64],
        row_width: usize,
    ) {
        round_readouts
            .iter()
            .zip(values.chunks(row_width))
            .for_each(|(&RoundReadout { key, .. }, row)| {
                readouts.insert(key, row.to_vec());
            });
    }

    fn kv_page_region(&self, kv_page: u32) -> Result<CudaDeviceRegion, CudaBackendError> {
        self.memory
            .kv_page_pool
            .kv_page_region(kv_page)
            .map_err(CudaBackendError::KvPageRegionNotCarved)
    }

    fn mid_segment_snapshot_fragment_address_words(
        &self,
        mid_segment_snapshot_saves: &[&RecurrentStateSnapshotSave],
    ) -> Result<Vec<u32>, CudaBackendError> {
        let mid_segment_snapshot_capacity = self.step_capacity.device.mid_segment_snapshot_capacity;

        u32::try_from(mid_segment_snapshot_saves.len())
            .ok()
            .filter(|&mid_segment_snapshot_count| {
                mid_segment_snapshot_count <= mid_segment_snapshot_capacity.get()
            })
            .ok_or(CudaBackendError::RoundMidSegmentSnapshotsPastCapacity {
                mid_segment_snapshot_count: mid_segment_snapshot_saves.len(),
                mid_segment_snapshot_capacity,
            })
            .and_then(|_| {
                mid_segment_snapshot_saves
                    .iter()
                    .map(
                        |RecurrentStateSnapshotSave {
                             snapshot_kv_pages, ..
                         }| {
                            self.recurrent_state_fragment_addresses(snapshot_kv_pages)
                        },
                    )
                    .collect::<Result<Vec<Vec<u64>>, CudaBackendError>>()
                    .map(|addresses| {
                        addresses
                            .into_iter()
                            .flatten()
                            .flat_map(|address| {
                                let [b0, b1, b2, b3, b4, b5, b6, b7] = address.to_le_bytes();

                                [
                                    u32::from_le_bytes([b0, b1, b2, b3]),
                                    u32::from_le_bytes([b4, b5, b6, b7]),
                                ]
                            })
                            .collect()
                    })
            })
    }

    fn mid_segment_snapshot_region_writes<'values>(
        CudaStepMetadataRegions {
            sequence_mid_segment_snapshot_starts: snapshot_starts_region,
            sequence_mid_segment_snapshot_counts: snapshot_counts_region,
            mid_segment_snapshot_token_counts_in_segment: token_offsets_region,
            mid_segment_snapshot_fragment_addresses: fragment_addresses_region,
            region_byte_offsets,
            ..
        }: &CudaStepMetadataRegions,
        RoundMetadata {
            sequence_mid_segment_snapshot_starts,
            sequence_mid_segment_snapshot_counts,
            mid_segment_snapshot_token_counts_in_segment,
            ..
        }: &'values RoundMetadata,
        mid_segment_snapshot_fragment_address_words: &'values [u32],
    ) -> [StepMetadataRegionWrite<'values>; 4] {
        [
            StepMetadataRegionWrite::for_region(
                snapshot_starts_region,
                region_byte_offsets.sequence_mid_segment_snapshot_starts,
                sequence_mid_segment_snapshot_starts,
            ),
            StepMetadataRegionWrite::for_region(
                snapshot_counts_region,
                region_byte_offsets.sequence_mid_segment_snapshot_counts,
                sequence_mid_segment_snapshot_counts,
            ),
            StepMetadataRegionWrite::for_region(
                token_offsets_region,
                region_byte_offsets.mid_segment_snapshot_token_counts_in_segment,
                mid_segment_snapshot_token_counts_in_segment,
            ),
            StepMetadataRegionWrite::for_region(
                fragment_addresses_region,
                region_byte_offsets.mid_segment_snapshot_fragment_addresses,
                mid_segment_snapshot_fragment_address_words,
            ),
        ]
    }

    fn prepare_device_memory(
        kernels: &CudaKernels,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        memory: &CudaMemoryLayout,
        vocabulary_token_ids: &AllowedTokenIdSet,
        weight_upload_encoder: &mut WeightUploadEncoder,
    ) -> Result<(), CudaBackendError> {
        Self::upload_weights(
            kernels,
            checkpoint,
            &memory.weight_uploads,
            weight_upload_encoder,
        )
        .and_then(|()| Self::upload_vocabulary_token_bits(kernels, memory, vocabulary_token_ids))
        .and_then(|()| {
            kernels
                .device()
                .zero_memory(&memory.workspace.attention.key_split_fold_counters)
                .map_err(CudaBackendError::AttentionKeySplitFoldCountersNotZeroed)
        })
    }

    fn prepare_state(
        &self,
        PlannedSequence {
            scheduled,
            recurrent_state_pages,
            initial_saves,
            ..
        }: &PlannedSequence<'_>,
    ) -> Result<(), CudaBackendError> {
        match &scheduled.recurrent_state_source {
            RecurrentStateSource::Resident => Ok(()),
            RecurrentStateSource::Snapshot { snapshot_kv_pages } => {
                self.copy_kv_pages(snapshot_kv_pages, recurrent_state_pages)
            }
            RecurrentStateSource::Zeroed => {
                recurrent_state_pages
                    .iter()
                    .try_for_each(|&recurrent_state_page| {
                        self.kv_page_region(recurrent_state_page)
                            .and_then(|region| {
                                self.kernels
                                    .device()
                                    .zero_memory(&region)
                                    .map_err(CudaBackendError::RecurrentStatePageNotZeroed)
                            })
                    })
            }
        }
        .and_then(|()| {
            initial_saves
                .iter()
                .try_for_each(|save| self.save_snapshot(recurrent_state_pages, save))
        })
    }

    fn read_out(
        &self,
        RoundBatch {
            token_count,
            logit_readouts,
            hidden_state_readouts,
            ..
        }: &RoundBatch<'_, '_>,
        readouts: &mut BTreeMap<ReadoutKey, Vec<f64>>,
        highest_readouts: &mut BTreeMap<ReadoutKey, HighestLogit>,
    ) -> Result<(), CudaBackendError> {
        let workspace = &self.memory.workspace;
        let CudaReadoutRowSizes {
            hidden_width,
            hidden_row_byte_count,
            ..
        } = self.readout_row_sizes;
        let readout_count = logit_readouts
            .len()
            .saturating_add(hidden_state_readouts.len());

        u32::try_from(readout_count)
            .map_err(CudaBackendError::ReadoutCountExceedsU32)
            .and_then(|readout_count| {
                NonZeroU32::new(readout_count).map_or(Ok(()), |readout_rows| {
                    self.round_launches
                        .readout_gather
                        .enqueue_all(
                            &self.kernels,
                            ReadoutGatherCounts {
                                final_hidden_state_rows: *token_count,
                                readout_rows,
                            },
                        )
                        .map_err(CudaBackendError::ReadoutGatherFailed)
                })
            })
            .and_then(|()| self.read_out_logits(logit_readouts, readouts, highest_readouts))
            .and_then(|()| match &self.round_launches.hidden_state_readout {
                CudaHiddenStateReadoutLaunches::FinalHiddenStates
                    if hidden_state_readouts.is_empty() =>
                {
                    Ok(())
                }
                CudaHiddenStateReadoutLaunches::FinalHiddenStates => self
                    .downloaded(
                        &workspace.readout_rows,
                        logit_readouts.len().saturating_mul(hidden_row_byte_count),
                        hidden_state_readouts
                            .len()
                            .saturating_mul(hidden_row_byte_count),
                        &Bf16Dtype,
                    )
                    .map(|values| {
                        Self::insert_rows(readouts, hidden_state_readouts, &values, hidden_width);
                    }),
                CudaHiddenStateReadoutLaunches::Program(readout_program) => self
                    .read_out_through_program(
                        readout_program,
                        logit_readouts.len(),
                        hidden_state_readouts,
                        readouts,
                    ),
            })
    }

    fn read_out_highest_vocabulary_logits(
        &self,
        logit_projection: &ChunkedLogitProjection,
        first_highest_logit_chunk_row: usize,
        highest_logit_readouts: &[RoundReadout],
        highest_readouts: &mut BTreeMap<ReadoutKey, HighestLogit>,
    ) -> Result<(), CudaBackendError> {
        let highest_row_byte_count = HighestVocabularyLogitRow::row_byte_count();

        u32::try_from(highest_logit_readouts.len())
            .map_err(CudaBackendError::HighestLogitRowCountExceedsU32)
            .and_then(|highest_logit_row_count| {
                NonZeroU32::new(highest_logit_row_count).map_or(Ok(()), |highest_logit_row_count| {
                    logit_projection
                        .find_highest_vocabulary_logits(
                            &self.kernels,
                            first_highest_logit_chunk_row,
                            highest_logit_row_count,
                        )
                        .map_err(CudaBackendError::HighestVocabularyLogitRowsFailed)
                        .and_then(|()| {
                            self.downloaded_bytes(
                                &logit_projection.highest_logits_region(),
                                first_highest_logit_chunk_row
                                    .saturating_mul(highest_row_byte_count),
                                highest_logit_readouts
                                    .len()
                                    .saturating_mul(highest_row_byte_count),
                            )
                        })
                        .and_then(|bytes| {
                            HighestVocabularyLogitRow::decoded_rows(&bytes)
                                .map_err(CudaBackendError::HighestLogitsNotDecodable)
                        })
                        .and_then(|highest_rows| {
                            highest_logit_readouts
                                .iter()
                                .zip(highest_rows)
                                .try_for_each(|(&RoundReadout { key, .. }, highest_row)| {
                                    Self::highest_logit(key, highest_row).map(|highest_logit| {
                                        highest_readouts.insert(key, highest_logit);
                                    })
                                })
                        })
                })
            })
    }

    fn read_out_logit_chunk(
        &self,
        logit_projection: &ChunkedLogitProjection,
        full_readouts: &[RoundReadout],
        readouts: &mut BTreeMap<ReadoutKey, Vec<f64>>,
    ) -> Result<(), CudaBackendError> {
        if full_readouts.is_empty() {
            return Ok(());
        }

        self.downloaded(
            &logit_projection.logit_chunk_region(),
            0,
            full_readouts
                .len()
                .saturating_mul(self.readout_row_sizes.logit_row_byte_count),
            &F32Dtype,
        )
        .map(|values| {
            Self::insert_rows(
                readouts,
                full_readouts,
                &values,
                self.readout_row_sizes.vocabulary_width,
            );
        })
    }

    fn read_out_logits(
        &self,
        logit_readouts: &[RoundReadout],
        readouts: &mut BTreeMap<ReadoutKey, Vec<f64>>,
        highest_readouts: &mut BTreeMap<ReadoutKey, HighestLogit>,
    ) -> Result<(), CudaBackendError> {
        match self.round_launches.logit_projection {
            CudaLogitProjection::Enabled(logit_projection) => logit_readouts
                .chunks(self.step_capacity.host.batch_row_capacity.get())
                .try_fold(0_usize, |first_input_row, chunk| {
                    u32::try_from(chunk.len())
                        .map_err(CudaBackendError::ReadoutChunkRowsExceedU32)
                        .and_then(|row_count| {
                            NonZeroU32::new(row_count).ok_or(CudaBackendError::ReadoutChunkEmpty)
                        })
                        .and_then(|row_count| {
                            logit_projection
                                .launch_chunk(&self.kernels, first_input_row, row_count)
                                .map_err(CudaBackendError::LogitChunkFailed)
                        })
                        .and_then(|()| {
                            let full_row_count = chunk
                                .iter()
                                .take_while(|&&RoundReadout { kind, .. }| {
                                    kind == ReadoutKind::Logits
                                })
                                .count();
                            let (full_readouts, highest_logit_readouts) =
                                chunk.split_at(full_row_count);

                            self.read_out_logit_chunk(&logit_projection, full_readouts, readouts)
                                .and_then(|()| {
                                    self.read_out_highest_vocabulary_logits(
                                        &logit_projection,
                                        full_row_count,
                                        highest_logit_readouts,
                                        highest_readouts,
                                    )
                                })
                        })
                        .map(|()| first_input_row.saturating_add(chunk.len()))
                })
                .map(drop),
            CudaLogitProjection::Disabled => {
                let requested_row_count = logit_readouts.len();

                (requested_row_count == 0).then_some(()).ok_or(
                    CudaBackendError::LogitReadoutDisabled {
                        requested_row_count,
                    },
                )
            }
        }
    }

    fn read_out_through_program(
        &self,
        CudaReadoutProgramLaunches {
            kernel_launch_list,
            final_hidden_state_rows,
            returned_planes,
            returned_width,
            chunk_row_capacity,
        }: &CudaReadoutProgramLaunches,
        first_readout_row: usize,
        hidden_state_readouts: &[RoundReadout],
        readouts: &mut BTreeMap<ReadoutKey, Vec<f64>>,
    ) -> Result<(), CudaBackendError> {
        let hidden_row_byte_count = self.readout_row_sizes.hidden_row_byte_count;

        hidden_state_readouts
            .chunks(chunk_row_capacity.get())
            .try_fold(first_readout_row, |chunk_first_row, chunk| {
                let chunk_byte_count = chunk.len().saturating_mul(hidden_row_byte_count);

                u32::try_from(chunk.len())
                    .map_err(CudaBackendError::ReadoutChunkRowsExceedU32)
                    .and_then(|chunk_rows| {
                        NonZeroU32::new(chunk_rows).ok_or(CudaBackendError::ReadoutChunkEmpty)
                    })
                    .and_then(|chunk_rows| {
                        self.memory
                            .workspace
                            .readout_rows
                            .sub_region(
                                chunk_first_row.saturating_mul(hidden_row_byte_count),
                                chunk_byte_count,
                            )
                            .and_then(|source| {
                                final_hidden_state_rows.sub_region(0, chunk_byte_count).map(
                                    |destination| RegionCopy {
                                        source,
                                        destination,
                                    },
                                )
                            })
                            .map_err(CudaBackendError::ReadoutChunkNotCarved)
                            .and_then(
                                |RegionCopy {
                                     source,
                                     destination,
                                 }| {
                                    self.kernels
                                        .device()
                                        .copy_within_device(&source, &destination)
                                        .map_err(CudaBackendError::ReadoutChunkNotCopied)
                                },
                            )
                            .and_then(|()| {
                                kernel_launch_list
                                    .launch_all_and_await(
                                        &self.kernels,
                                        ReadoutProgramCounts { chunk_rows },
                                    )
                                    .map_err(CudaBackendError::ReadoutProgramFailed)
                            })
                    })
                    .and_then(|()| {
                        returned_planes
                            .iter()
                            .map(|CudaReturnedReadoutPlane { rows, width }| {
                                self.downloaded(
                                    rows,
                                    0,
                                    chunk
                                        .len()
                                        .saturating_mul(*width)
                                        .saturating_mul(size_of::<f32>()),
                                    &F32Dtype,
                                )
                            })
                            .collect::<Result<Vec<Vec<f64>>, CudaBackendError>>()
                    })
                    .map(|plane_values| {
                        let values: Vec<f64> = (0..chunk.len())
                            .flat_map(|row_index| {
                                plane_values.iter().zip(returned_planes).flat_map(
                                    move |(values, CudaReturnedReadoutPlane { width, .. })| {
                                        values
                                            .chunks(*width)
                                            .nth(row_index)
                                            .into_iter()
                                            .flatten()
                                            .copied()
                                    },
                                )
                            })
                            .collect();

                        Self::insert_rows(readouts, chunk, &values, *returned_width);

                        chunk_first_row.saturating_add(chunk.len())
                    })
            })
            .map(drop)
    }

    fn recurrent_state_fragment_addresses(
        &self,
        recurrent_state_pages: &[u32],
    ) -> Result<Vec<u64>, CudaBackendError> {
        self.memory
            .recurrent_state_fragment_map
            .placements
            .iter()
            .map(
                |&CudaRecurrentStateFragmentPlacement {
                     ordinal_among_recurrent_state_pages,
                     byte_offset_in_kv_page,
                 }| {
                    usize::try_from(ordinal_among_recurrent_state_pages)
                        .ok()
                        .and_then(|ordinal_among_recurrent_state_pages| {
                            recurrent_state_pages.get(ordinal_among_recurrent_state_pages)
                        })
                        .ok_or(CudaBackendError::RecurrentStatePageOrdinalPastAssignment {
                            ordinal_among_recurrent_state_pages,
                        })
                        .and_then(|&kv_page| self.kv_page_region(kv_page))
                        .and_then(|CudaDeviceRegion { device_pointer, .. }| {
                            device_pointer
                                .checked_add(byte_offset_in_kv_page)
                                .ok_or(CudaBackendError::RecurrentStateFragmentAddressOverflow)
                        })
                },
            )
            .collect()
    }

    fn save_round_snapshots(
        &self,
        RoundBatch { segments, .. }: &RoundBatch<'_, '_>,
    ) -> Result<(), CudaBackendError> {
        segments.iter().try_for_each(
            |RoundSegment {
                 planned,
                 segment:
                     SequenceSegment {
                         end_of_segment_saves,
                         ..
                     },
                 ..
             }| {
                end_of_segment_saves
                    .iter()
                    .try_for_each(|save| self.save_snapshot(planned.recurrent_state_pages, save))
            },
        )
    }

    fn save_snapshot(
        &self,
        recurrent_state_pages: &[u32],
        RecurrentStateSnapshotSave {
            snapshot_kv_pages, ..
        }: &RecurrentStateSnapshotSave,
    ) -> Result<(), CudaBackendError> {
        self.copy_kv_pages(recurrent_state_pages, snapshot_kv_pages)
    }

    fn upload_assigned_sequence_pages(
        &self,
        PlannedSequence {
            scheduled,
            sequence_slot_tables:
                CudaSequenceSlotTables {
                    kv_page_table_region,
                    recurrent_state_fragment_addresses,
                    ..
                },
            recurrent_state_pages,
            ..
        }: &PlannedSequence<'_>,
    ) -> Result<(), CudaBackendError> {
        match &scheduled.pages_source {
            SequencePagesSource::Assigned { kv_pages, .. } => self
                .kernels
                .device()
                .copy_to_device(
                    kv_page_table_region,
                    0,
                    &kv_pages
                        .iter()
                        .flat_map(|kv_page| kv_page.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .map_err(CudaBackendError::KvPageTableNotWritten)
                .and_then(|()| {
                    self.recurrent_state_fragment_addresses(recurrent_state_pages)
                        .map(|addresses| {
                            addresses
                                .into_iter()
                                .flat_map(u64::to_le_bytes)
                                .collect::<Vec<u8>>()
                        })
                        .and_then(|address_bytes| {
                            self.kernels
                                .device()
                                .copy_to_device(
                                    recurrent_state_fragment_addresses,
                                    0,
                                    &address_bytes,
                                )
                                .map_err(
                                    CudaBackendError::RecurrentStateFragmentAddressesNotWritten,
                                )
                        })
                }),
            SequencePagesSource::Resident => Ok(()),
        }
    }

    fn upload_metadata(
        &self,
        RoundBatch {
            metadata,
            mid_segment_snapshot_saves,
            ..
        }: &RoundBatch<'_, '_>,
        step_metadata_bytes: &mut [u8],
    ) -> Result<(), CudaBackendError> {
        self.mid_segment_snapshot_fragment_address_words(mid_segment_snapshot_saves)
            .and_then(|mid_segment_snapshot_fragment_address_words| {
                self.upload_metadata_regions(
                    metadata,
                    &mid_segment_snapshot_fragment_address_words,
                    step_metadata_bytes,
                )
            })
    }

    fn upload_metadata_regions(
        &self,
        metadata: &RoundMetadata,
        mid_segment_snapshot_fragment_address_words: &[u32],
        step_metadata_bytes: &mut [u8],
    ) -> Result<(), CudaBackendError> {
        let regions = &self.memory.workspace.metadata;
        let region_byte_offsets = &regions.region_byte_offsets;
        let attention_query_tile_words: Vec<u32> = metadata
            .attention_query_tiles
            .iter()
            .flat_map(|tile| tile.to_device_words())
            .collect();
        let delta_rule_chunk_words: Vec<u32> = metadata
            .delta_rule_chunks
            .iter()
            .flat_map(|chunk| chunk.to_device_words())
            .collect();
        let convolution_token_chunk_words: Vec<u32> = metadata
            .convolution_token_chunks
            .iter()
            .flat_map(|chunk| chunk.to_device_words())
            .collect();
        let region_write = StepMetadataRegionWrite::for_region;

        [
            region_write(
                &regions.token_ids,
                region_byte_offsets.token_ids,
                &metadata.token_ids,
            ),
            region_write(
                &regions.token_positions,
                region_byte_offsets.token_positions,
                &metadata.token_positions,
            ),
            region_write(
                &regions.token_page_table_offsets,
                region_byte_offsets.token_page_table_offsets,
                &metadata.token_page_table_offsets,
            ),
            region_write(
                &regions.readout_row_indices,
                region_byte_offsets.readout_row_indices,
                &metadata.readout_row_indices,
            ),
            region_write(
                &regions.sequence_token_starts,
                region_byte_offsets.sequence_token_starts,
                &metadata.sequence_token_starts,
            ),
            region_write(
                &regions.sequence_token_counts,
                region_byte_offsets.sequence_token_counts,
                &metadata.sequence_token_counts,
            ),
            region_write(
                &regions.sequence_slots,
                region_byte_offsets.sequence_slots,
                &metadata.sequence_slots,
            ),
            region_write(
                &regions.attention_query_tiles,
                region_byte_offsets.attention_query_tiles,
                &attention_query_tile_words,
            ),
            region_write(
                &regions.delta_rule_chunks,
                region_byte_offsets.delta_rule_chunks,
                &delta_rule_chunk_words,
            ),
            region_write(
                &regions.convolution_token_chunks,
                region_byte_offsets.convolution_token_chunks,
                &convolution_token_chunk_words,
            ),
            region_write(
                &regions.token_key_split_offsets,
                region_byte_offsets.token_key_split_offsets,
                &metadata.token_key_split_offsets,
            ),
        ]
        .into_iter()
        .chain(Self::mid_segment_snapshot_region_writes(
            regions,
            metadata,
            mid_segment_snapshot_fragment_address_words,
        ))
        .try_fold(0_usize, |furthest_written_end_in_span, region_write| {
            Self::write_metadata_region(step_metadata_bytes, region_write)
                .map(|written_end_in_span| furthest_written_end_in_span.max(written_end_in_span))
        })
        .and_then(|furthest_written_end_in_span| {
            step_metadata_bytes
                .get(..furthest_written_end_in_span)
                .ok_or(CudaBackendError::StepMetadataRegionPastItsSpan {
                    region_offset: 0,
                    value_byte_count: furthest_written_end_in_span,
                    span_byte_count: step_metadata_bytes.len(),
                })
        })
        .and_then(|written_bytes| {
            self.kernels
                .device()
                .copy_to_device(&regions.span, 0, written_bytes)
                .map_err(CudaBackendError::StepMetadataNotWritten)
        })
    }

    fn upload_vocabulary_token_bits(
        kernels: &CudaKernels,
        CudaMemoryLayout { logit_regions, .. }: &CudaMemoryLayout,
        AllowedTokenIdSet { bit_words }: &AllowedTokenIdSet,
    ) -> Result<(), CudaBackendError> {
        match logit_regions {
            CudaLogitRegions::LaidOut {
                vocabulary_token_bits,
                ..
            } => kernels
                .device()
                .copy_to_device(
                    vocabulary_token_bits,
                    0,
                    &bit_words
                        .iter()
                        .copied()
                        .chain(iter::repeat(0))
                        .flat_map(u32::to_le_bytes)
                        .take(vocabulary_token_bits.byte_count)
                        .collect::<Vec<u8>>(),
                )
                .map_err(CudaBackendError::VocabularyTokenBitsNotUploaded),
            CudaLogitRegions::NotLaidOut => Ok(()),
        }
    }

    fn upload_weights(
        kernels: &CudaKernels,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        weight_uploads: &[WeightUpload],
        weight_upload_encoder: &mut WeightUploadEncoder,
    ) -> Result<(), CudaBackendError> {
        let mut input_global_scale_by_its_tensor_name = BTreeMap::new();

        weight_uploads
            .iter()
            .try_for_each(|WeightUpload { region, source }| {
                weight_upload_encoder
                    .encoded(
                        source,
                        region.byte_count,
                        checkpoint,
                        &mut input_global_scale_by_its_tensor_name,
                    )
                    .map_err(CudaBackendError::WeightNotEncoded)
                    .and_then(|bytes| {
                        let size_mismatch = CudaBackendError::WeightUploadSizeMismatch {
                            upload_source: source.clone(),
                            upload_byte_count: bytes.len(),
                            region_byte_count: region.byte_count,
                        };

                        (bytes.len() == region.byte_count)
                            .then_some(bytes)
                            .ok_or(size_mismatch)
                            .and_then(|bytes| {
                                kernels
                                    .device()
                                    .copy_to_device(region, 0, &bytes)
                                    .map_err(CudaBackendError::WeightNotWritten)
                            })
                    })
            })
    }
    fn write_metadata_region(
        step_metadata_bytes: &mut [u8],
        StepMetadataRegionWrite {
            region_byte_offset_in_span: region_offset,
            region_byte_count,
            values,
        }: StepMetadataRegionWrite<'_>,
    ) -> Result<usize, CudaBackendError> {
        let value_byte_count = values.len().saturating_mul(size_of::<u32>());
        let written_end_in_span = region_offset.saturating_add(value_byte_count);
        let span_byte_count = step_metadata_bytes.len();

        (value_byte_count <= region_byte_count)
            .then_some(region_offset)
            .ok_or(CudaBackendError::StepMetadataPastItsRegion {
                region_offset,
                value_byte_count,
                region_byte_count,
            })
            .and_then(|region_offset| {
                step_metadata_bytes
                    .get_mut(region_offset..written_end_in_span)
                    .ok_or(CudaBackendError::StepMetadataRegionPastItsSpan {
                        region_offset,
                        value_byte_count,
                        span_byte_count,
                    })
            })
            .map(|region_bytes| {
                region_bytes
                    .as_chunks_mut::<{ size_of::<u32>() }>()
                    .0
                    .iter_mut()
                    .zip(values)
                    .for_each(|(value_bytes, value)| {
                        *value_bytes = value.to_le_bytes();
                    });

                written_end_in_span
            })
    }
}

impl Backend for CudaBackend {
    type Error = CudaBackendError;

    fn embedding_row_count(&self) -> u32 {
        self.memory.embedding.layout.row_count.get()
    }

    fn profile(&self) -> BackendProfile {
        self.profile
    }

    fn run_step(&mut self, step: &BackendStep) -> Result<BackendStepOutput, Self::Error> {
        let mut step_metadata_bytes = mem::take(&mut self.step_metadata_bytes);
        let output = StepPlan::new(
            step,
            &self.step_capacity.host,
            self.cache_capacity,
            &self.sequence_slots,
            self.memory
                .recurrent_state_fragment_map
                .kv_pages_per_recurrent_state,
            self.delta_rule_chunking,
        )
        .map_err(CudaBackendError::StepNotPlanned)
        .and_then(|plan| self.execute(&plan, &mut step_metadata_bytes))
        .and_then(|output| {
            self.sequence_slots
                .set_slot_pages_to_new_assignments_of_successful_step(step)
                .map_err(CudaBackendError::SequenceSlotPagesNotAssigned)
                .map(|()| output)
        });

        self.step_metadata_bytes = step_metadata_bytes;

        output
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
        &self.vocabulary_token_ids
    }
}
