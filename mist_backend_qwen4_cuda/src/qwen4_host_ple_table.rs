use std::num::NonZeroUsize;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_event::CudaEvent;
use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_host_ngram_table::qwen4_host_ngram_table::Qwen4HostNgramTable;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;

fn read_bf16_shards_into_host_buffer(
    shards: &[&LocatedTensor],
    table_slice: &mut [u8],
) -> Result<(), Qwen4CudaBackendError> {
    shards
        .iter()
        .try_fold(table_slice, |remaining, tensor| {
            usize::try_from(tensor.byte_range.length)
                .ok()
                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                .and_then(|shard_len| {
                    remaining
                        .split_at_mut_checked(shard_len)
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                        .and_then(|(slice, rest)| {
                            tensor
                                .read_exact_into(slice)
                                .map_err(|source| {
                                    Qwen4CudaBackendError::CheckpointTensorUnreadable {
                                        name: tensor.schema_entry.name.clone(),
                                        source: Box::new(source),
                                    }
                                })
                                .map(|()| rest)
                        })
                })
        })
        .map(|_| ())
}

#[derive(Clone, Copy, Debug)]
enum Bf16StagingSlot {
    First,
    Second,
}

impl Bf16StagingSlot {
    const fn toggled(self) -> Self {
        match self {
            Self::First => Self::Second,
            Self::Second => Self::First,
        }
    }
}

#[derive(Debug)]
struct Bf16HostNgramTable {
    table_bytes: Vec<u8>,
    pinned_staging: CudaPinnedHostAllocation,
    staging_slot_byte_count: usize,
    active_staging_slot: Bf16StagingSlot,
    row_byte_width: usize,
}

impl Bf16HostNgramTable {
    fn load(
        device: &CudaDevice,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        shard_names: &[String],
        row_byte_width: NonZeroUsize,
        max_tokens_per_step: NonZeroUsize,
    ) -> Result<Self, Qwen4CudaBackendError> {
        shard_names
            .iter()
            .map(|name| {
                checkpoint.tensor(name).map_err(|source| {
                    Qwen4CudaBackendError::CheckpointTensorUnreadable {
                        name: name.clone(),
                        source: Box::new(source),
                    }
                })
            })
            .collect::<Result<Vec<&LocatedTensor>, Qwen4CudaBackendError>>()
            .and_then(|shards| {
                shards
                    .iter()
                    .try_fold(
                        0_usize,
                        |acc,
                         &LocatedTensor {
                             schema_entry,
                             byte_range,
                             ..
                         }| {
                            usize::try_from(byte_range.length)
                                .ok()
                                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                .and_then(|shard_bytes| {
                                    (shard_bytes > 0
                                        && shard_bytes.is_multiple_of(row_byte_width.get()))
                                    .then_some(shard_bytes)
                                    .ok_or_else(|| Qwen4CudaBackendError::CheckpointTensorInvalid {
                                        name: schema_entry.name.clone(),
                                        reason: "BF16 PLE shard byte length is invalid",
                                    })
                                })
                                .and_then(|shard_bytes| {
                                    acc.checked_add(shard_bytes)
                                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                })
                        },
                    )
                    .and_then(|table_byte_count| {
                        max_tokens_per_step
                            .get()
                            .checked_mul(PLE_NGRAM_HEAD_COUNT)
                            .and_then(|rows| rows.checked_mul(row_byte_width.get()))
                            .and_then(|staging_slot_byte_count| {
                                staging_slot_byte_count
                                    .checked_mul(2)
                                    .and_then(|staging| {
                                        table_byte_count
                                            .checked_add(staging)
                                            .and_then(|_| NonZeroUsize::new(staging))
                                    })
                                    .map(|total_pinned_bytes| {
                                        (staging_slot_byte_count, total_pinned_bytes)
                                    })
                            })
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            .and_then(|(staging_slot_byte_count, total_pinned_bytes)| {
                                CudaPinnedHostAllocation::new(device, total_pinned_bytes)
                                    .map_err(Qwen4CudaBackendError::CudaDriver)
                                    .and_then(|pinned_staging| {
                                        let mut table_bytes = vec![0_u8; table_byte_count];
                                        match read_bf16_shards_into_host_buffer(
                                            &shards,
                                            &mut table_bytes,
                                        ) {
                                            Ok(()) => Ok(Self {
                                                table_bytes,
                                                pinned_staging,
                                                staging_slot_byte_count,
                                                active_staging_slot: Bf16StagingSlot::First,
                                                row_byte_width: row_byte_width.get(),
                                            }),
                                            Err(error) => {
                                                let _: Result<(), _> = pinned_staging.free(device);
                                                Err(error)
                                            }
                                        }
                                    })
                            })
                    })
            })
    }

    fn free(self, device: &CudaDevice) -> Result<(), Qwen4CudaBackendError> {
        self.pinned_staging
            .free(device)
            .map_err(Qwen4CudaBackendError::CudaDriver)
    }

    fn gather_and_enqueue_h2d(
        &mut self,
        device: &CudaDevice,
        transfer_stream: &CudaStream,
        ple_ready_event: &CudaEvent,
        destination: &CudaDeviceRegion,
        token_row_ids: &[[u64; PLE_NGRAM_HEAD_COUNT]],
    ) -> Result<(), Qwen4CudaBackendError> {
        let transfer_bytes = token_row_ids
            .len()
            .saturating_mul(PLE_NGRAM_HEAD_COUNT)
            .saturating_mul(self.row_byte_width);
        let slot_offset = match self.active_staging_slot {
            Bf16StagingSlot::First => 0,
            Bf16StagingSlot::Second => self.staging_slot_byte_count,
        };
        let source_offset = slot_offset;
        self.active_staging_slot = self.active_staging_slot.toggled();

        let table_slice = self.table_bytes.as_slice();
        let token_stride = PLE_NGRAM_HEAD_COUNT.saturating_mul(self.row_byte_width);
        let row_byte_width = self.row_byte_width;
        self.pinned_staging
            .as_mut_slice()
            .split_at_mut_checked(slot_offset)
            .and_then(|(_, slot_tail)| slot_tail.split_at_mut_checked(transfer_bytes))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(staging_active, _)| {
                token_row_ids
                    .iter()
                    .zip(staging_active.chunks_exact_mut(token_stride))
                    .try_for_each(|(row_ids, token_dst)| {
                        row_ids
                            .iter()
                            .zip(token_dst.chunks_exact_mut(row_byte_width))
                            .try_for_each(|(&row_index, head_dst)| {
                                let start = usize::try_from(row_index)
                                    .unwrap_or(0)
                                    .saturating_mul(row_byte_width);
                                let end = start.saturating_add(row_byte_width);
                                table_slice
                                    .get(start..end)
                                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                    .map(|source_row| head_dst.copy_from_slice(source_row))
                            })
                    })
            })
            .and_then(|()| {
                transfer_stream
                    .copy_pinned_host_to_device_async(
                        device,
                        &self.pinned_staging,
                        source_offset,
                        destination,
                        0,
                        transfer_bytes,
                    )
                    .and_then(|()| transfer_stream.record_event(device, ple_ready_event))
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
    }
}

#[derive(Debug)]
enum HostPleStorage {
    Fp8(Qwen4HostNgramTable),
    Bf16(Bf16HostNgramTable),
}

/// Host-RAM resident PLE n-gram lookup table with double-buffered page-locked H2D staging in either FP8 E4M3 (`Nvfp4Mixed`) or BF16 (`Bf16Reference`).
#[derive(Debug)]
pub struct Qwen4HostPleTable {
    storage: HostPleStorage,
}

impl Qwen4HostPleTable {
    pub fn load(
        device: &CudaDevice,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        dimensions: &Qwen4ModelDimensions,
        precision: Qwen4CheckpointPrecision,
        max_tokens_per_step: usize,
    ) -> Result<Self, Qwen4CudaBackendError> {
        let ple_prefix = format!(
            "model.language_model.layers.{}.ple",
            dimensions.ple_layer_index
        );
        let shard_names: Vec<String> = (0..dimensions.ple_shard_count.get())
            .map(|shard_index| {
                format!("{ple_prefix}.ple_embedding.ngram_embedding.shard_{shard_index}.weight")
            })
            .collect();

        usize::try_from(dimensions.ple_ngram_head_dim())
            .ok()
            .zip(NonZeroUsize::new(max_tokens_per_step))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(head_dim, max_tokens)| match precision {
                Qwen4CheckpointPrecision::Nvfp4Mixed => NonZeroUsize::new(head_dim)
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .and_then(|row_byte_width| {
                        let scale_name =
                            format!("{ple_prefix}.ple_embedding.ngram_embedding.weight_scale");
                        Qwen4HostNgramTable::load_from_checkpoint(
                            device,
                            checkpoint,
                            &shard_names,
                            &scale_name,
                            row_byte_width,
                            max_tokens,
                        )
                        .map(HostPleStorage::Fp8)
                        .map_err(Qwen4CudaBackendError::HostNgramTable)
                    }),
                Qwen4CheckpointPrecision::Bf16Reference => head_dim
                    .checked_mul(size_of::<u16>())
                    .and_then(NonZeroUsize::new)
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .and_then(|row_byte_width| {
                        Bf16HostNgramTable::load(
                            device,
                            checkpoint,
                            &shard_names,
                            row_byte_width,
                            max_tokens,
                        )
                        .map(HostPleStorage::Bf16)
                    }),
            })
            .map(|storage| Self { storage })
    }

    pub const fn fp8_weight_scale(&self) -> Option<f32> {
        match &self.storage {
            HostPleStorage::Fp8(table) => Some(table.weight_scale()),
            HostPleStorage::Bf16(_) => None,
        }
    }

    pub fn free(self, device: &CudaDevice) -> Result<(), Qwen4CudaBackendError> {
        match self.storage {
            HostPleStorage::Fp8(table) => table
                .free(device)
                .map_err(Qwen4CudaBackendError::HostNgramTable),
            HostPleStorage::Bf16(table) => table.free(device),
        }
    }

    pub fn gather_and_enqueue_h2d(
        &mut self,
        device: &CudaDevice,
        transfer_stream: &CudaStream,
        ple_ready_event: &CudaEvent,
        fp8_staging_region: &CudaDeviceRegion,
        bf16_embeddings_region: &CudaDeviceRegion,
        token_row_ids: &[[u64; PLE_NGRAM_HEAD_COUNT]],
    ) -> Result<(), Qwen4CudaBackendError> {
        match &mut self.storage {
            HostPleStorage::Fp8(table) => table
                .gather_and_enqueue_host_to_device(
                    device,
                    transfer_stream,
                    ple_ready_event,
                    fp8_staging_region,
                    token_row_ids,
                )
                .map_err(Qwen4CudaBackendError::HostNgramTable),
            HostPleStorage::Bf16(table) => table.gather_and_enqueue_h2d(
                device,
                transfer_stream,
                ple_ready_event,
                bf16_embeddings_region,
                token_row_ids,
            ),
        }
    }

    pub fn total_host_memory_bytes(&self) -> u64 {
        match &self.storage {
            HostPleStorage::Fp8(table) => table.total_host_memory_bytes() as u64,
            HostPleStorage::Bf16(table) => table
                .table_bytes
                .len()
                .saturating_add(table.pinned_staging.byte_count())
                as u64,
        }
    }
}
