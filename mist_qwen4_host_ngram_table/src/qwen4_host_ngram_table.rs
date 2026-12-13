use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_event::CudaEvent;
use mist_cuda_driver_api::cuda_pinned_host_atomic_buffer::CudaPinnedHostAtomicBuffer;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_dtype::safetensors_dtype::SafetensorsDtype;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::ple_gather_pool::PleGatherPool;
use crate::qwen4_host_ngram_table_error::Qwen4HostNgramTableError;
use crate::staging_slot::StagingSlot;

/// FP8 E4M3 positive NaN encoding (`0b0111_1111`).
const FP8_E4M3_POSITIVE_NAN: u8 = 0x7F;
/// FP8 E4M3 negative NaN encoding (`0b1111_1111`).
const FP8_E4M3_NEGATIVE_NAN: u8 = 0xFF;

struct PinnedStagingLayout {
    staging_slot_byte_count: usize,
    total_pinned_staging_words: NonZeroUsize,
}

/// Host-RAM resident FP8 E4M3 PLE n-gram table with double-buffered page-locked async H2D staging
/// and a persistent worker pool for parallel host-side n-gram gathering.
#[derive(Debug)]
pub struct Qwen4HostNgramTable {
    gather_pool: PleGatherPool,
    pinned_staging: Arc<CudaPinnedHostAtomicBuffer>,
    staging_events: [CudaEvent; 2],
    staging_slot_in_flight: [bool; 2],
    table_byte_count: usize,
    staging_slot_byte_count: usize,
    active_staging_slot: StagingSlot,
    row_count: u64,
    row_byte_width: usize,
    weight_scale: f32,
    max_tokens_per_step: usize,
}

impl Qwen4HostNgramTable {
    /// Loads and verifies all FP8 E4M3 n-gram shards into host RAM alongside two page-locked
    /// transfer staging slots for overlapped async H2D copies.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4HostNgramTableError`] when any shard or scale tensor is missing, malformed,
    /// contains an FP8 E4M3 NaN (`0x7F`/`0xFF`), or staging cannot be pinned in host RAM.
    pub fn load_from_checkpoint(
        device: &CudaDevice,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        shard_tensor_names: &[String],
        weight_scale_tensor_name: &str,
        row_byte_width: NonZeroUsize,
        max_tokens_per_step: NonZeroUsize,
    ) -> Result<Self, Qwen4HostNgramTableError> {
        if shard_tensor_names.is_empty() {
            return Err(Qwen4HostNgramTableError::EmptyShardList);
        }

        let weight_scale = Self::read_weight_scale(checkpoint, weight_scale_tensor_name)?;
        let shard_tensors = Self::locate_shards(checkpoint, shard_tensor_names, row_byte_width)?;
        let table_byte_count =
            shard_tensors
                .iter()
                .fold(0_usize, |accumulator, LocatedTensor { byte_range, .. }| {
                    accumulator.saturating_add(usize::try_from(byte_range.length).unwrap_or(0))
                });
        let row_count = (table_byte_count / row_byte_width) as u64;
        let PinnedStagingLayout {
            staging_slot_byte_count,
            total_pinned_staging_words,
        } = Self::checked_layout_bytes(table_byte_count, row_byte_width, max_tokens_per_step)?;

        let worker_count = thread::available_parallelism().map_or(1, NonZeroUsize::get);
        let pinned_staging = CudaPinnedHostAtomicBuffer::new(device, total_pinned_staging_words)
            .map_err(Qwen4HostNgramTableError::CudaDriver)?;

        let mut table_bytes = vec![0_u8; table_byte_count];
        let staging_events =
            match Self::stream_and_verify_shards(&shard_tensors, &mut table_bytes, worker_count)
                .and_then(|()| {
                    CudaEvent::new(device)
                        .and_then(|first_event| {
                            CudaEvent::new(device).map(|second_event| [first_event, second_event])
                        })
                        .map_err(Qwen4HostNgramTableError::CudaDriver)
                }) {
                Ok(events) => events,
                Err(error) => {
                    let _: Result<(), _> = pinned_staging.free(device);
                    return Err(error);
                }
            };

        let table_bytes = Arc::new(table_bytes);
        let pinned_staging = Arc::new(pinned_staging);
        let gather_pool = PleGatherPool::new(
            table_bytes,
            Arc::clone(&pinned_staging),
            row_byte_width.get(),
            worker_count,
        );

        Ok(Self {
            gather_pool,
            pinned_staging,
            staging_events,
            staging_slot_in_flight: [false, false],
            table_byte_count,
            staging_slot_byte_count,
            active_staging_slot: StagingSlot::First,
            row_count,
            row_byte_width: row_byte_width.get(),
            weight_scale,
            max_tokens_per_step: max_tokens_per_step.get(),
        })
    }

    /// Explicitly stops persistent gather workers, destroys staging events, and frees the
    /// page-locked staging allocation on `device`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4HostNgramTableError::CudaDriver`] when freeing resources fails.
    pub fn free(mut self, device: &CudaDevice) -> Result<(), Qwen4HostNgramTableError> {
        self.gather_pool.shutdown();
        drop(self.gather_pool);
        let [first_event, second_event] = self.staging_events;
        let first_destroy = first_event
            .destroy(device)
            .map_err(Qwen4HostNgramTableError::CudaDriver);
        let second_destroy = second_event
            .destroy(device)
            .map_err(Qwen4HostNgramTableError::CudaDriver);
        let free_pinned = Arc::try_unwrap(self.pinned_staging).map_or(Ok(()), |pinned| {
            pinned
                .free(device)
                .map_err(Qwen4HostNgramTableError::CudaDriver)
        });
        first_destroy.and(second_destroy).and(free_pinned)
    }

    /// Gathers all `token_row_ids.len() * 16` FP8 rows into the active double-buffered pinned
    /// staging slot using the persistent worker pool, queues an asynchronous host-to-device copy on
    /// `transfer_stream`, and records `transfer_complete_event`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4HostNgramTableError`] when `token_row_ids.len()` exceeds staging capacity,
    /// any row index is out of bounds, or the CUDA async copy / event record fails.
    pub fn gather_and_enqueue_host_to_device(
        &mut self,
        device: &CudaDevice,
        transfer_stream: &CudaStream,
        transfer_complete_event: &CudaEvent,
        destination_device_region: &CudaDeviceRegion,
        token_row_ids: &[[u64; PLE_NGRAM_HEAD_COUNT]],
    ) -> Result<(), Qwen4HostNgramTableError> {
        let token_count = token_row_ids.len();
        if token_count > self.max_tokens_per_step {
            return Err(Qwen4HostNgramTableError::StepTokenCountExceedsCapacity {
                token_count,
                max_tokens_per_step: self.max_tokens_per_step,
            });
        }

        for row_ids in token_row_ids {
            for &row_index in row_ids {
                if row_index >= self.row_count {
                    return Err(Qwen4HostNgramTableError::RowIndexOutOfBounds {
                        row_index,
                        row_count: self.row_count,
                    });
                }
            }
        }

        let transfer_bytes = token_count
            .saturating_mul(PLE_NGRAM_HEAD_COUNT)
            .saturating_mul(self.row_byte_width);
        let [first_event, second_event] = &self.staging_events;
        let [first_in_flight, second_in_flight] = &mut self.staging_slot_in_flight;
        let (slot_event, slot_in_flight, slot_offset_in_staging) = match self.active_staging_slot {
            StagingSlot::First => (first_event, first_in_flight, 0_usize),
            StagingSlot::Second => (second_event, second_in_flight, self.staging_slot_byte_count),
        };
        let source_offset_bytes = slot_offset_in_staging;
        self.active_staging_slot = self.active_staging_slot.toggled();

        let sync_prior = if *slot_in_flight {
            slot_event.synchronize(device)
        } else {
            Ok(())
        };

        sync_prior
            .map_err(Qwen4HostNgramTableError::CudaDriver)
            .and_then(|()| {
                if transfer_bytes > 0 {
                    self.gather_pool.gather(source_offset_bytes, token_row_ids)
                } else {
                    Ok(())
                }
            })
            .and_then(|()| {
                transfer_stream
                    .copy_pinned_atomic_host_to_device_async(
                        device,
                        &self.pinned_staging,
                        source_offset_bytes,
                        destination_device_region,
                        0,
                        transfer_bytes,
                    )
                    .and_then(|()| transfer_stream.record_event(device, slot_event))
                    .and_then(|()| transfer_stream.record_event(device, transfer_complete_event))
                    .map_err(Qwen4HostNgramTableError::CudaDriver)
            })
            .map(|()| {
                *slot_in_flight = true;
            })
    }

    /// Returns total rows stored across all loaded shards.
    #[must_use]
    pub const fn row_count(&self) -> u64 {
        self.row_count
    }

    /// Returns the total host RAM bytes accounted for by the table and both page-locked staging slots.
    #[must_use]
    pub fn total_host_memory_bytes(&self) -> usize {
        self.table_byte_count
            .saturating_add(self.pinned_staging.byte_count())
    }

    /// Returns the validated FP8 dequantization weight scale.
    #[must_use]
    pub const fn weight_scale(&self) -> f32 {
        self.weight_scale
    }

    fn checked_layout_bytes(
        table_byte_count: usize,
        row_byte_width: NonZeroUsize,
        max_tokens_per_step: NonZeroUsize,
    ) -> Result<PinnedStagingLayout, Qwen4HostNgramTableError> {
        max_tokens_per_step
            .get()
            .checked_mul(PLE_NGRAM_HEAD_COUNT)
            .and_then(|rows| rows.checked_mul(row_byte_width.get()))
            .and_then(|staging_slot_byte_count| {
                staging_slot_byte_count
                    .checked_mul(2)
                    .and_then(|staging_bytes| {
                        table_byte_count.checked_add(staging_bytes).and_then(|_| {
                            staging_bytes
                                .checked_div(size_of::<u64>())
                                .and_then(NonZeroUsize::new)
                        })
                    })
                    .map(|total_pinned_staging_words| PinnedStagingLayout {
                        staging_slot_byte_count,
                        total_pinned_staging_words,
                    })
            })
            .ok_or(Qwen4HostNgramTableError::ByteSizeOverflow)
    }

    fn chunk_contains_fp8_nan(chunk: &[u8]) -> bool {
        let (words, tail) = chunk.as_chunks::<8>();
        words.iter().any(|&word_bytes| {
            let masked = u64::from_le_bytes(word_bytes) & 0x7F7F_7F7F_7F7F_7F7F;
            let diff = masked ^ 0x7F7F_7F7F_7F7F_7F7F;
            (diff.wrapping_sub(0x0101_0101_0101_0101) & !diff & 0x8080_8080_8080_8080) != 0
        }) || tail
            .iter()
            .any(|&byte| byte == FP8_E4M3_POSITIVE_NAN || byte == FP8_E4M3_NEGATIVE_NAN)
    }

    fn locate_shards<'checkpoint>(
        checkpoint: &'checkpoint ValidatedSafetensorsCheckpoint,
        shard_tensor_names: &[String],
        row_byte_width: NonZeroUsize,
    ) -> Result<Vec<&'checkpoint LocatedTensor>, Qwen4HostNgramTableError> {
        let row_byte_width_u64 = row_byte_width.get() as u64;

        shard_tensor_names
            .iter()
            .map(|name| {
                checkpoint.tensor(name).map_err(|source| {
                    Qwen4HostNgramTableError::CheckpointTensorUnreadable {
                        name: name.clone(),
                        source: Box::new(source),
                    }
                })
            })
            .collect::<Result<Vec<&LocatedTensor>, Qwen4HostNgramTableError>>()?
            .into_iter()
            .map(|tensor| {
                if tensor.schema_entry.dtype.safetensors_dtype() != SafetensorsDtype::F8E4m3 {
                    return Err(Qwen4HostNgramTableError::ShardDtypeNotFp8E4m3 {
                        name: tensor.schema_entry.name.clone(),
                    });
                }
                let byte_length = tensor.byte_range.length;
                if byte_length == 0
                    || byte_length
                        .checked_rem(row_byte_width_u64)
                        .is_none_or(|remainder| remainder != 0)
                {
                    return Err(Qwen4HostNgramTableError::ShardByteLengthInvalid {
                        name: tensor.schema_entry.name.clone(),
                        byte_length,
                        row_byte_width: row_byte_width.get(),
                    });
                }
                Ok(tensor)
            })
            .collect()
    }

    fn read_weight_scale(
        checkpoint: &ValidatedSafetensorsCheckpoint,
        weight_scale_tensor_name: &str,
    ) -> Result<f32, Qwen4HostNgramTableError> {
        let tensor = checkpoint
            .tensor(weight_scale_tensor_name)
            .map_err(
                |source| Qwen4HostNgramTableError::CheckpointTensorUnreadable {
                    name: weight_scale_tensor_name.to_owned(),
                    source: Box::new(source),
                },
            )?;
        let raw_bytes = tensor.read_bytes().map_err(|source| {
            Qwen4HostNgramTableError::CheckpointTensorUnreadable {
                name: weight_scale_tensor_name.to_owned(),
                source: Box::new(source),
            }
        })?;
        let scalar_bytes: [u8; 4] =
            raw_bytes
                .try_into()
                .map_err(|_| Qwen4HostNgramTableError::WeightScaleInvalid {
                    name: weight_scale_tensor_name.to_owned(),
                })?;
        let scale = f32::from_le_bytes(scalar_bytes);

        (scale.is_finite() && scale > 0.0)
            .then_some(scale)
            .ok_or_else(|| Qwen4HostNgramTableError::WeightScaleInvalid {
                name: weight_scale_tensor_name.to_owned(),
            })
    }

    fn stream_and_verify_shards(
        shard_tensors: &[&LocatedTensor],
        mut remaining_destination: &mut [u8],
        worker_count: usize,
    ) -> Result<(), Qwen4HostNgramTableError> {
        for tensor in shard_tensors {
            let shard_length = usize::try_from(tensor.byte_range.length).unwrap_or(0);
            let (shard_slice, rest) = remaining_destination
                .split_at_mut_checked(shard_length)
                .unwrap_or((&mut [], &mut []));
            remaining_destination = rest;

            tensor.read_exact_into(shard_slice).map_err(|source| {
                Qwen4HostNgramTableError::CheckpointTensorUnreadable {
                    name: tensor.schema_entry.name.clone(),
                    source: Box::new(source),
                }
            })?;

            Self::verify_no_fp8_nan(&tensor.schema_entry.name, shard_slice, worker_count)?;
        }

        Ok(())
    }

    fn verify_no_fp8_nan(
        shard_name: &str,
        bytes: &[u8],
        worker_count: usize,
    ) -> Result<(), Qwen4HostNgramTableError> {
        let chunk_size = bytes.len().div_ceil(worker_count.max(1)).max(1);
        let found_nan = AtomicBool::new(false);

        thread::scope(|scope| {
            bytes.chunks(chunk_size).try_for_each(|chunk| {
                let flag = &found_nan;
                thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        if Self::chunk_contains_fp8_nan(chunk) {
                            flag.store(true, Ordering::Relaxed);
                        }
                    })
                    .map(drop)
                    .map_err(Qwen4HostNgramTableError::WorkerThreadSpawnFailed)
            })
        })
        .and_then(|()| {
            if found_nan.load(Ordering::Relaxed)
                && let Some((byte_offset, &byte)) = bytes.iter().enumerate().find(|&(_, &byte)| {
                    byte == FP8_E4M3_POSITIVE_NAN || byte == FP8_E4M3_NEGATIVE_NAN
                })
            {
                Err(Qwen4HostNgramTableError::Fp8NanInShard {
                    name: shard_name.to_owned(),
                    byte_offset,
                    byte,
                })
            } else {
                Ok(())
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Qwen4HostNgramTable;

    #[test]
    fn swar_fp8_nan_check_detects_aligned_and_tail_nans() {
        assert!(!Qwen4HostNgramTable::chunk_contains_fp8_nan(&[
            0x00, 0x38, 0x7E, 0xFE, 0x01, 0x02, 0x03, 0x04, 0x7E
        ]));
        assert!(Qwen4HostNgramTable::chunk_contains_fp8_nan(&[
            0x00, 0x00, 0x7F, 0x00, 0x00, 0x00, 0x00, 0x00
        ]));
        assert!(Qwen4HostNgramTable::chunk_contains_fp8_nan(&[
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF
        ]));
        assert!(Qwen4HostNgramTable::chunk_contains_fp8_nan(&[
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7F
        ]));
        assert!(Qwen4HostNgramTable::chunk_contains_fp8_nan(&[0xFF]));
    }
}
