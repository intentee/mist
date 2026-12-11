use mist_cuda_arena_layout::cuda_lm_head_weight::CudaLmHeadWeight;
use mist_cuda_arena_layout::cuda_logit_regions::CudaLogitRegions;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::cuda_step_capacity::CudaStepCapacity;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_whole_vocabulary_argmax_per_token_chunk::whole_vocabulary_argmax_per_token_chunk::WholeVocabularyArgmaxPerTokenChunk;

use crate::cuda_backend_error::CudaBackendError;

#[derive(Clone, Copy, Debug)]
pub enum CudaLogitProjection {
    Enabled(WholeVocabularyArgmaxPerTokenChunk),
    Disabled,
}

impl CudaLogitProjection {
    pub fn of_memory_layout(
        CudaMemoryLayout {
            embedding,
            logit_regions,
            workspace,
            ..
        }: &CudaMemoryLayout,
        &CudaStepCapacity {
            batch_row_capacity, ..
        }: &CudaStepCapacity,
    ) -> Result<Self, CudaBackendError> {
        match *logit_regions {
            CudaLogitRegions::LaidOut {
                lm_head: CudaLmHeadWeight { rows },
                logits,
                vocabulary_token_bits,
                highest_logits,
            } => WholeVocabularyArgmaxPerTokenChunk::new(
                LinearRows {
                    input_rows: workspace.readout_rows,
                    weight: rows,
                    row_count: batch_row_capacity,
                    input_column_count: embedding.layout.width,
                    output_column_count: embedding.layout.row_count,
                    output_rows: logits,
                },
                vocabulary_token_bits,
                highest_logits,
            )
            .map(Self::Enabled)
            .map_err(CudaBackendError::LogitProjectionLaunchInvalid),
            CudaLogitRegions::NotLaidOut => Ok(Self::Disabled),
        }
    }
}
