use std::num::NonZeroU32;

use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_memory_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::embedding_layout::EmbeddingLayout;
use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;

use crate::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;

#[derive(Debug)]
pub struct CudaActivationStore {
    pub rows: CudaDeviceAllocation,
    pub row_count: NonZeroU32,
}

impl CudaActivationStore {
    /// # Errors
    ///
    /// Returns the [`CudaSingleLayerStreamingError`] of an embedding that cannot be read or uploaded, of token ids that cannot be uploaded, or of rows the device cannot hold or gather.
    pub fn gathered_from_embedding(
        kernels: &CudaKernels,
        &EmbeddingLayout {
            row_count: embedding_row_count,
            width,
            dtype,
            ..
        }: &EmbeddingLayout,
        embedding_tensor: &LocatedTensor,
        prompt_token_id_of_each_store_row: &[u32],
    ) -> Result<Self, CudaSingleLayerStreamingError> {
        let device = kernels.device();

        u32::try_from(prompt_token_id_of_each_store_row.len())
            .map_err(CudaSingleLayerStreamingError::ActivationRowsExceedU32)
            .and_then(|row_count| {
                NonZeroU32::new(row_count).ok_or(CudaSingleLayerStreamingError::NoStoreRows)
            })
            .and_then(|row_count| {
                embedding_tensor
                    .read_bytes()
                    .map_err(CudaSingleLayerStreamingError::EmbeddingNotRead)
                    .and_then(|bytes| {
                        Self::uploaded(
                            device,
                            &bytes,
                            CudaSingleLayerStreamingError::EmbeddingNotUploaded,
                        )
                    })
                    .and_then(|embedding_rows| {
                        Self::uploaded(
                            device,
                            &prompt_token_id_of_each_store_row
                                .iter()
                                .flat_map(|token_id| token_id.to_le_bytes())
                                .collect::<Vec<u8>>(),
                            CudaSingleLayerStreamingError::TokenIdsNotUploaded,
                        )
                        .and_then(|token_ids| {
                            checked_region_byte_count(
                                &[row_count.get(), width.get()],
                                size_of::<u16>(),
                            )
                            .ok_or(
                                CudaSingleLayerStreamingError::ActivationStoreByteCountOverflow {
                                    row_count,
                                },
                            )
                            .and_then(|byte_count| {
                                device.allocate_memory(byte_count).map_err(
                                    CudaSingleLayerStreamingError::ActivationStoreNotAllocated,
                                )
                            })
                            .and_then(|rows| {
                                let gather = GatherEmbeddingRows {
                                    embedding_rows: *embedding_rows,
                                    embedding_row_count,
                                    column_count: width,
                                    token_ids: *token_ids,
                                    token_count: row_count,
                                    gathered_rows: *rows,
                                };

                                match dtype {
                                    DenseFloatDtype::Bf16 => kernels.gather_embedding_rows(gather),
                                    DenseFloatDtype::F32 => {
                                        kernels.gather_f32_embedding_rows(gather)
                                    }
                                }
                                .map_err(CudaSingleLayerStreamingError::EmbeddingRowsNotGathered)
                                .and_then(|()| {
                                    device
                                        .free_memory(embedding_rows)
                                        .map_err(CudaSingleLayerStreamingError::EmbeddingNotFreed)
                                })
                                .and_then(|()| {
                                    device
                                        .free_memory(token_ids)
                                        .map_err(CudaSingleLayerStreamingError::TokenIdsNotFreed)
                                })
                                .map(|()| Self { rows, row_count })
                            })
                        })
                    })
            })
    }

    /// # Errors
    ///
    /// Returns [`CudaSingleLayerStreamingError::ActivationStoreNotFreed`] when the device does not free the rows.
    pub fn released(self, device: &CudaDevice) -> Result<(), CudaSingleLayerStreamingError> {
        device
            .free_memory(self.rows)
            .map_err(CudaSingleLayerStreamingError::ActivationStoreNotFreed)
    }

    /// # Errors
    ///
    /// Returns [`CudaSingleLayerStreamingError::WholeModelKvPageNotSized`] when the whole model's KV page cannot be sized.
    pub fn with_whole_model_kv_page_size(
        &self,
        decoder_layout: &DecoderLayout,
        max_context_tokens: u64,
    ) -> Result<CudaActivationStoreAndKvPageSize, CudaSingleLayerStreamingError> {
        ReservedCudaBackend::whole_model_bytes_per_kv_page(decoder_layout, max_context_tokens)
            .map_err(CudaSingleLayerStreamingError::WholeModelKvPageNotSized)
            .map(
                |whole_model_bytes_per_kv_page| CudaActivationStoreAndKvPageSize {
                    activation_store: *self.rows,
                    whole_model_bytes_per_kv_page,
                },
            )
    }

    fn uploaded(
        device: &CudaDevice,
        bytes: &[u8],
        not_uploaded: fn(CudaDriverError) -> CudaSingleLayerStreamingError,
    ) -> Result<CudaDeviceAllocation, CudaSingleLayerStreamingError> {
        device
            .allocate_memory(bytes.len())
            .and_then(|allocation| {
                device
                    .copy_to_device(&allocation, 0, bytes)
                    .map(|()| allocation)
            })
            .map_err(not_uploaded)
    }
}
