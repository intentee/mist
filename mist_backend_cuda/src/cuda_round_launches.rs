use mist_batch_dimension_expressions::forward_pass_count_expression::ForwardPassCountExpression;
use mist_batch_dimension_expressions::forward_pass_counts::ForwardPassCounts;
use mist_batch_dimension_expressions::readout_gather_count_expression::ReadoutGatherCountExpression;
use mist_batch_dimension_expressions::readout_gather_counts::ReadoutGatherCounts;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::cuda_step_capacity::CudaStepCapacity;
use mist_cuda_decision_head_launch_plan::cuda_hidden_state_readout_launches::CudaHiddenStateReadoutLaunches;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;
use mist_cuda_embedding_lookup_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_forward_pass_builder::cuda_forward_pass_builder::CudaForwardPassBuilder;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernels::kernel_launch::KernelLaunch;
use mist_cuda_kernels::kernel_launch_list::KernelLaunchList;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;

use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_logit_projection::CudaLogitProjection;

#[derive(Clone, Debug)]
pub struct CudaRoundLaunches {
    pub forward_pass: KernelLaunchList<ForwardPassCountExpression>,
    pub readout_gather: KernelLaunchList<ReadoutGatherCountExpression>,
    pub logit_projection: CudaLogitProjection,
    pub hidden_state_readout: CudaHiddenStateReadoutLaunches,
}

impl CudaRoundLaunches {
    pub(crate) fn of_memory_layout(
        memory: &CudaMemoryLayout,
        step_capacity: &CudaStepCapacity,
        forward_pass_purpose: &CudaForwardPassPurpose,
    ) -> Result<Self, CudaBackendError> {
        let mut readout_gather = KernelLaunchListBuilder::new(ReadoutGatherCounts {
            final_hidden_state_rows: step_capacity.token_budget,
            readout_rows: step_capacity.token_budget,
        });

        Self::forward_pass_launches(memory, step_capacity, forward_pass_purpose).and_then(
            |forward_pass| {
                readout_gather
                    .push(KernelLaunch::EmbeddingLookup(
                        EmbeddingLookupLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
                            embedding_rows: memory.workspace.final_hidden,
                            embedding_row_count: ReadoutGatherCountExpression::FinalHiddenRows,
                            column_count: memory.embedding.layout.width,
                            token_ids: memory.workspace.metadata.readout_row_indices,
                            token_count: ReadoutGatherCountExpression::ReadoutRows,
                            gathered_rows: memory.workspace.readout_rows,
                        }),
                    ))
                    .map_err(CudaBackendError::ReadoutGatherLaunchInvalid)
                    .and_then(|()| {
                        CudaLogitProjection::of_memory_layout(memory, step_capacity).and_then(
                            |logit_projection| {
                                CudaHiddenStateReadoutLaunches::of_regions(
                                    &memory.hidden_state_readout,
                                )
                                .map_err(CudaBackendError::HiddenStateReadoutLaunchesNotBuilt)
                                .map(|hidden_state_readout| Self {
                                    forward_pass,
                                    readout_gather: readout_gather.finish(),
                                    logit_projection,
                                    hidden_state_readout,
                                })
                            },
                        )
                    })
            },
        )
    }

    pub(crate) fn with_forward_pass_of_purpose(
        self,
        memory: &CudaMemoryLayout,
        step_capacity: &CudaStepCapacity,
        forward_pass_purpose: &CudaForwardPassPurpose,
    ) -> Result<Self, CudaBackendError> {
        Self::forward_pass_launches(memory, step_capacity, forward_pass_purpose).map(
            |forward_pass| Self {
                forward_pass,
                ..self
            },
        )
    }

    fn forward_pass_launches(
        memory: &CudaMemoryLayout,
        &CudaStepCapacity {
            token_budget,
            batch_row_capacity,
            kv_page_table_entry_count,
            attention_key_split_record_capacity,
            mid_segment_snapshot_capacity,
            ..
        }: &CudaStepCapacity,
        forward_pass_purpose: &CudaForwardPassPurpose,
    ) -> Result<KernelLaunchList<ForwardPassCountExpression>, CudaBackendError> {
        CudaForwardPassBuilder::new(
            memory,
            ForwardPassCounts {
                tokens: token_budget,
                sequences: batch_row_capacity,
                attention_query_tiles: token_budget,
                delta_rule_chunks: token_budget,
                convolution_token_chunks: token_budget,
                attention_key_split_thread_blocks_per_token: attention_key_split_record_capacity,
            },
            kv_page_table_entry_count,
            mid_segment_snapshot_capacity,
            forward_pass_purpose,
        )
        .into_launch_list()
        .map_err(CudaBackendError::ForwardPassNotBuilt)
    }
}
