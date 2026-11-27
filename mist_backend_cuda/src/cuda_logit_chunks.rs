use mist_cuda_kernels::linear_rows::LinearRows;
use mist_cuda_kernels::logit_chunks::LogitChunks;
use mist_cuda_kernels::logit_weight::LogitWeight;
use mist_cuda_memory_layout::cuda_lm_head_weight::CudaLmHeadWeight;
use mist_cuda_memory_layout::cuda_logit_regions::CudaLogitRegions;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;
use mist_dtype::safetensors_dtype::SafetensorsDtype;

use crate::cuda_backend_error::CudaBackendError;

#[derive(Clone, Copy, Debug)]
pub enum CudaLogitChunks {
    LaidOut(LogitChunks),
    NotLaidOut,
}

impl CudaLogitChunks {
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
                lm_head: CudaLmHeadWeight { rows, dtype },
                logits,
            } => LogitChunks::new(
                LinearRows {
                    input_rows: workspace.readout_rows,
                    weight: rows,
                    row_count: batch_row_capacity,
                    input_column_count: embedding.layout.width,
                    output_column_count: embedding.layout.row_count,
                    output_rows: logits,
                },
                match dtype {
                    SafetensorsDtype::Bf16 => LogitWeight::Bf16,
                    SafetensorsDtype::F32 => LogitWeight::F32,
                },
            )
            .map(Self::LaidOut)
            .map_err(CudaBackendError::KernelLaunchNotValid),
            CudaLogitRegions::NotLaidOut => Ok(Self::NotLaidOut),
        }
    }
}
