use mist_cuda_kernels::forward_pass_count_expression::ForwardPassCountExpression;
use mist_cuda_kernels::forward_pass_counts::ForwardPassCounts;
use mist_cuda_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_kernels::kernel_launch::KernelLaunch;
use mist_cuda_kernels::kernel_launch_list::KernelLaunchList;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;
use mist_cuda_kernels::readout_count_expression::ReadoutCountExpression;
use mist_cuda_kernels::readout_counts::ReadoutCounts;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_step_capacity::CudaStepCapacity;

use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_forward_pass_builder::CudaForwardPassBuilder;
use crate::cuda_logit_projection::CudaLogitProjection;
use crate::step_limits::StepLimits;

#[derive(Clone, Debug)]
pub struct CudaStepLaunches {
    pub forward: KernelLaunchList<ForwardPassCountExpression>,
    pub readout_gather: KernelLaunchList<ReadoutCountExpression>,
    pub logit_projection: CudaLogitProjection,
}

impl CudaStepLaunches {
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
        let mut readout_gather = KernelLaunchListBuilder::new(ReadoutCounts {
            final_hidden_rows: token_budget,
            readout_rows: token_budget,
        });

        CudaForwardPassBuilder::new(
            memory,
            limits,
            ForwardPassCounts {
                tokens: token_budget,
                sequences: batch_row_capacity,
                page_table_entries: page_table_entry_capacity,
            },
        )
        .into_launch_list()
        .and_then(|forward| {
            readout_gather
                .push(KernelLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
                    embedding_rows: memory.workspace.final_hidden,
                    embedding_row_count: ReadoutCountExpression::FinalHiddenRows,
                    column_count: memory.embedding.layout.width,
                    token_ids: memory.workspace.metadata.readout_row_indices,
                    token_count: ReadoutCountExpression::ReadoutRows,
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
