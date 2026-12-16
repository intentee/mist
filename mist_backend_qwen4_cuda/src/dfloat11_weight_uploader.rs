use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::thread;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_dfloat11::dfloat11_encoded_matrix::Dfloat11EncodedMatrix;

use crate::arena_builder::ArenaBuilder;
use crate::arena_carver::ArenaCarver;
use crate::arena_slice_plan::ArenaSlicePlan;
use crate::dfloat11_device_matrix::Dfloat11DeviceMatrix;
use crate::initialized_device_allocation::InitializedDeviceAllocation;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::resolved_dfloat11_upload::ResolvedDfloat11Upload;

fn encode_u32_slice_le(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len().saturating_mul(size_of::<u32>()));
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

struct PlannedDfloat11Matrix {
    codebook_words: ArenaSlicePlan,
    sign_mantissa: ArenaSlicePlan,
    exponent_bitstream: ArenaSlicePlan,
    block_bit_offsets: ArenaSlicePlan,
    thread_bit_offsets: ArenaSlicePlan,
    element_count: NonZeroU32,
    uncompressed_bytes: usize,
}

/// Encodes raw BF16 matrices in parallel on CPU and uploads all compressed payloads into one device arena.
pub struct Dfloat11WeightUploader {
    encoded: Vec<Dfloat11EncodedMatrix>,
}

impl Dfloat11WeightUploader {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            encoded: Vec::new(),
        }
    }

    pub fn encode_batch_parallel(
        &mut self,
        raw_matrices: &[&[u8]],
    ) -> Result<Vec<usize>, Qwen4CudaBackendError> {
        if raw_matrices.is_empty() {
            return Ok(Vec::new());
        }
        let count = raw_matrices.len();
        let worker_count = thread::available_parallelism()
            .map_or(1, NonZeroUsize::get)
            .min(count);
        let chunk_len = count.div_ceil(worker_count);
        let mut results: Vec<Result<Dfloat11EncodedMatrix, Qwen4CudaBackendError>> = (0..count)
            .map(|_| Err(Qwen4CudaBackendError::ByteSizeOverflow))
            .collect();

        thread::scope(|scope| {
            raw_matrices
                .chunks(chunk_len)
                .zip(results.chunks_mut(chunk_len))
                .try_for_each(|(input_chunk, output_chunk)| {
                    thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            for (&raw_bytes, dst_slot) in input_chunk.iter().zip(output_chunk) {
                                *dst_slot = Dfloat11EncodedMatrix::encode_bf16_bytes(raw_bytes)
                                    .map_err(Qwen4CudaBackendError::Dfloat11Encoding);
                            }
                        })
                        .map(drop)
                        .map_err(Qwen4CudaBackendError::WorkerThreadSpawnFailed)
                })
        })
        .and_then(|()| {
            results
                .into_iter()
                .try_fold(Vec::with_capacity(count), |mut indices, slot| {
                    slot.map(|matrix| {
                        let idx = self.encoded.len();
                        self.encoded.push(matrix);
                        indices.push(idx);
                        indices
                    })
                })
        })
    }

    #[must_use]
    pub const fn encoded_count(&self) -> usize {
        self.encoded.len()
    }

    pub fn upload_and_resolve<TValue>(
        self,
        device: &CudaDevice,
        resolve: impl FnOnce(&[Dfloat11DeviceMatrix]) -> Result<TValue, Qwen4CudaBackendError>,
    ) -> Result<ResolvedDfloat11Upload<TValue>, Qwen4CudaBackendError> {
        if self.encoded.is_empty() {
            return resolve(&[]).map(|value| ResolvedDfloat11Upload {
                allocation: None,
                value,
            });
        }

        let mut builder = ArenaBuilder::default();
        let plans: Vec<PlannedDfloat11Matrix> = self
            .encoded
            .iter()
            .map(|matrix| {
                let codebook_bytes = matrix
                    .codebook()
                    .gpu_words()
                    .len()
                    .saturating_mul(size_of::<u32>());
                let sign_mantissa_bytes = matrix.sign_mantissa().len();
                let bitstream_bytes = matrix
                    .exponent_bitstream()
                    .len()
                    .saturating_mul(size_of::<u32>());
                let block_offsets_bytes = matrix
                    .block_bit_offsets()
                    .len()
                    .saturating_mul(size_of::<u32>());
                let thread_offsets_bytes = matrix
                    .thread_bit_offsets()
                    .len()
                    .saturating_mul(size_of::<u32>());
                let uncompressed_bytes =
                    (matrix.element_count().get() as usize).saturating_mul(size_of::<u16>());
                PlannedDfloat11Matrix {
                    codebook_words: builder.reserve(codebook_bytes),
                    sign_mantissa: builder.reserve(sign_mantissa_bytes),
                    exponent_bitstream: builder.reserve(bitstream_bytes),
                    block_bit_offsets: builder.reserve(block_offsets_bytes),
                    thread_bit_offsets: builder.reserve(thread_offsets_bytes),
                    element_count: matrix.element_count(),
                    uncompressed_bytes,
                }
            })
            .collect();

        builder
            .total_bytes()
            .and_then(|total_bytes| {
                device
                    .allocate_memory(total_bytes)
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
            .and_then(|allocation| {
                InitializedDeviceAllocation::initialize_or_free(device, allocation, |region| {
                    Self::populate_arena(device, region, &self.encoded, &plans)
                        .and_then(|matrices| resolve(&matrices))
                })
                .map(|InitializedDeviceAllocation { allocation, value }| {
                    ResolvedDfloat11Upload {
                        allocation: Some(allocation),
                        value,
                    }
                })
            })
    }

    fn populate_arena(
        device: &CudaDevice,
        arena: &CudaDeviceRegion,
        encoded: &[Dfloat11EncodedMatrix],
        plans: &[PlannedDfloat11Matrix],
    ) -> Result<Vec<Dfloat11DeviceMatrix>, Qwen4CudaBackendError> {
        let mut carver = ArenaCarver::new(arena);
        let mut matrices = Vec::with_capacity(plans.len());

        encoded
            .iter()
            .zip(plans)
            .try_for_each(|(matrix, plan)| {
                let codebook_words = carver.carve(plan.codebook_words);
                let sign_mantissa = carver.carve(plan.sign_mantissa);
                let exponent_bitstream = carver.carve(plan.exponent_bitstream);
                let block_bit_offsets = carver.carve(plan.block_bit_offsets);
                let thread_bit_offsets = carver.carve(plan.thread_bit_offsets);

                let codebook_bytes = encode_u32_slice_le(matrix.codebook().gpu_words());
                let bitstream_bytes = encode_u32_slice_le(matrix.exponent_bitstream());
                let block_offsets_bytes = encode_u32_slice_le(matrix.block_bit_offsets());
                let thread_offsets_bytes = encode_u32_slice_le(matrix.thread_bit_offsets());

                device
                    .copy_to_device(&codebook_words, 0, &codebook_bytes)
                    .and_then(|()| device.copy_to_device(&sign_mantissa, 0, matrix.sign_mantissa()))
                    .and_then(|()| device.copy_to_device(&exponent_bitstream, 0, &bitstream_bytes))
                    .and_then(|()| {
                        device.copy_to_device(&block_bit_offsets, 0, &block_offsets_bytes)
                    })
                    .and_then(|()| {
                        device.copy_to_device(&thread_bit_offsets, 0, &thread_offsets_bytes)
                    })
                    .map_err(Qwen4CudaBackendError::CudaDriver)
                    .map(|()| {
                        matrices.push(Dfloat11DeviceMatrix {
                            codebook_words,
                            sign_mantissa,
                            exponent_bitstream,
                            block_bit_offsets,
                            thread_bit_offsets,
                            element_count: plan.element_count,
                            uncompressed_bytes: plan.uncompressed_bytes,
                        });
                    })
            })
            .and_then(|()| carver.finish().map(|()| matrices))
    }
}
