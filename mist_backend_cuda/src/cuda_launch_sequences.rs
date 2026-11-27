use mist_cuda_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_kernels::kernel_launch::KernelLaunch;
use mist_cuda_kernels::launch_sequence::LaunchSequence;
use mist_cuda_kernels::launch_sequence_builder::LaunchSequenceBuilder;
use mist_cuda_kernels::readout_count::ReadoutCount;
use mist_cuda_kernels::readout_counts::ReadoutCounts;
use mist_cuda_kernels::round_count::RoundCount;
use mist_cuda_kernels::round_counts::RoundCounts;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;

use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_forward_pass::CudaForwardPass;
use crate::cuda_logit_projection::CudaLogitProjection;
use crate::step_limits::StepLimits;

#[derive(Clone, Debug)]
pub struct CudaLaunchSequences {
    pub forward: LaunchSequence<RoundCount>,
    pub readout_gather: LaunchSequence<ReadoutCount>,
    pub logit_projection: CudaLogitProjection,
}

impl CudaLaunchSequences {
    pub fn of_memory_layout(
        memory: &CudaMemoryLayout,
        limits: &StepLimits,
        step_capacity: &CudaStepCapacity,
    ) -> Result<Self, CudaBackendError> {
        let &CudaStepCapacity {
            token_budget,
            batch_row_capacity,
            page_table_entry_capacity,
        } = step_capacity;
        let mut readout_gather = LaunchSequenceBuilder::new(ReadoutCounts {
            tokens: token_budget,
            readout_rows: token_budget,
        });

        CudaForwardPass::new(
            memory,
            limits,
            RoundCounts {
                tokens: token_budget,
                sequences: batch_row_capacity,
                page_table_entries: page_table_entry_capacity,
            },
        )
        .into_launch_sequence()
        .and_then(|forward| {
            readout_gather
                .push(KernelLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
                    embedding_rows: memory.workspace.final_hidden,
                    embedding_row_count: ReadoutCount::Tokens,
                    column_count: memory.embedding.layout.width,
                    token_ids: memory.workspace.metadata.readout_row_indices,
                    token_count: ReadoutCount::ReadoutRows,
                    gathered_rows: memory.workspace.readout_rows,
                }))
                .map_err(CudaBackendError::KernelLaunchInvalidAtStepCapacity)
                .and_then(|()| {
                    CudaLogitProjection::of_memory_layout(memory, step_capacity).map(
                        |logit_projection| Self {
                            forward,
                            readout_gather: readout_gather.finish(),
                            logit_projection,
                        },
                    )
                })
        })
    }
}
