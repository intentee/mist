use std::ffi::c_void;
use std::ptr;

use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::attend_kv_ring_and_gate::AttendKvRingAndGate;
use crate::commit_qsa_tail_history::CommitQsaTailHistory;
use crate::compress_index_keys::CompressIndexKeys;
use crate::constants::QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_HEAD_DIM;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM;
use crate::prepare_index_queries::PrepareIndexQueries;
use crate::prepare_qkv_and_write_kv_pages::PrepareQkvAndWriteKvPages;
use crate::prepare_qkv_and_write_kv_ring::PrepareQkvAndWriteKvRing;
use crate::qwen4_sparse_attention_kernel::Qwen4SparseAttentionKernel;
use crate::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;
use crate::qwen4_sparse_attention_launch::Qwen4SparseAttentionLaunch;
use crate::score_and_select_key_blocks::ScoreAndSelectKeyBlocks;
use crate::sparse_attend_and_gate::SparseAttendAndGate;

const SCORE_SELECT_BLOCK_THREADS: u32 = 256;
const SPARSE_ATTEND_BLOCK_THREADS: u32 = 256;

#[derive(Debug)]
pub struct Qwen4SparseAttentionKernels {
    kernels: LoadedCudaKernelFamily<Qwen4SparseAttentionKernel>,
}

impl Qwen4SparseAttentionKernels {
    /// Loads all Qwen4 sparse attention kernels onto `device`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4SparseAttentionKernelsError::KernelsNotLoaded`] if any cubin fails to load.
    pub fn load(device: &CudaDevice) -> Result<Self, Qwen4SparseAttentionKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(Qwen4SparseAttentionKernelsError::KernelsNotLoaded)
    }

    /// Validates arguments and enqueues `launch` on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4SparseAttentionKernelsError`] on invalid buffers, unsupported geometry, or launch failure.
    pub fn launch_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        launch: &Qwen4SparseAttentionLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        match *launch {
            Qwen4SparseAttentionLaunch::AttendKvRingAndGate(arguments) => {
                self.launch_attend_kv_ring_and_gate(device, stream, arguments, dependent_launch)
            }
            Qwen4SparseAttentionLaunch::CommitQsaTailHistory(arguments) => {
                self.launch_commit_qsa_tail_history(device, stream, arguments, dependent_launch)
            }
            Qwen4SparseAttentionLaunch::CompressIndexKeys(arguments) => {
                self.launch_compress_index_keys(device, stream, arguments, dependent_launch)
            }
            Qwen4SparseAttentionLaunch::PrepareIndexQueries(arguments) => {
                self.launch_prepare_index_queries(device, stream, arguments, dependent_launch)
            }
            Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvPages(arguments) => self
                .launch_prepare_qkv_and_write_kv_pages(device, stream, arguments, dependent_launch),
            Qwen4SparseAttentionLaunch::PrepareQkvAndWriteKvRing(arguments) => self
                .launch_prepare_qkv_and_write_kv_ring(device, stream, arguments, dependent_launch),
            Qwen4SparseAttentionLaunch::ScoreAndSelectKeyBlocks(arguments) => {
                self.launch_score_and_select_key_blocks(device, stream, arguments, dependent_launch)
            }
            Qwen4SparseAttentionLaunch::SparseAttendAndGate(arguments) => {
                self.launch_sparse_attend_and_gate(device, stream, arguments, dependent_launch)
            }
        }
    }

    /// Unloads all loaded Qwen4 sparse attention kernel modules from `device`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4SparseAttentionKernelsError::KernelsNotUnloaded`] if unloading fails.
    pub fn unload(self, device: &CudaDevice) -> Result<(), Qwen4SparseAttentionKernelsError> {
        self.kernels
            .unload(device)
            .map_err(Qwen4SparseAttentionKernelsError::KernelsNotUnloaded)
    }

    fn launch_attend_kv_ring_and_gate(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: AttendKvRingAndGate,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        let total_heads = arguments.validate()?;
        let mut pointers = [
            arguments.prepared_queries.device_pointer,
            arguments.attention_gate_rows.device_pointer,
            arguments.key_ring.device_pointer,
            arguments.value_ring.device_pointer,
            arguments.token_slots.device_pointer,
            arguments.token_positions.device_pointer,
            arguments.slot_min_valid_kv_positions.device_pointer,
            arguments.attention_output.device_pointer,
        ];
        let [
            prepared_queries_ptr,
            gate_rows_ptr,
            key_ring_ptr,
            value_ring_ptr,
            token_slots_ptr,
            token_positions_ptr,
            slot_min_valid_kv_ptr,
            attention_output_ptr,
        ] = &mut pointers;
        let mut dims = [
            arguments.query_head_count.get(),
            arguments.kv_head_count.get(),
            arguments.head_dim.get(),
            arguments.ring_capacity.get(),
            arguments.effective_window.get(),
            arguments.token_count.get(),
            arguments.kv_position_offset,
        ];
        let [
            query_heads_arg,
            kv_heads_arg,
            head_dim_arg,
            ring_capacity_arg,
            effective_window_arg,
            token_count_arg,
            kv_position_offset_arg,
        ] = &mut dims;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4SparseAttentionKernel::AttendKvRingAndGate,
                shape: GridAndBlockDimensions {
                    block_count_x: total_heads,
                    block_count_y: 1,
                    threads_per_block: SPARSE_ATTEND_BLOCK_THREADS,
                },
            },
            &mut [
                ptr::from_mut(prepared_queries_ptr).cast(),
                ptr::from_mut(gate_rows_ptr).cast(),
                ptr::from_mut(key_ring_ptr).cast(),
                ptr::from_mut(value_ring_ptr).cast(),
                ptr::from_mut(token_slots_ptr).cast(),
                ptr::from_mut(token_positions_ptr).cast(),
                ptr::from_mut(slot_min_valid_kv_ptr).cast(),
                ptr::from_mut(query_heads_arg).cast(),
                ptr::from_mut(kv_heads_arg).cast(),
                ptr::from_mut(head_dim_arg).cast(),
                ptr::from_mut(ring_capacity_arg).cast(),
                ptr::from_mut(effective_window_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                ptr::from_mut(attention_output_ptr).cast(),
                ptr::from_mut(kv_position_offset_arg).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_commit_qsa_tail_history(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: CommitQsaTailHistory,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        arguments.validate()?;
        let mut pointers = [
            arguments.saved_index_qk_rows.device_pointer,
            arguments.compression_tail_states.device_pointer,
            arguments.sequence_slots.device_pointer,
            arguments.sequence_token_starts.device_pointer,
            arguments.accepted_token_counts.device_pointer,
            arguments.sequence_past_lengths.device_pointer,
        ];
        let [
            qk_ptr,
            tail_ptr,
            slots_ptr,
            starts_ptr,
            counts_ptr,
            past_ptr,
        ] = &mut pointers;
        let mut strides = [
            arguments.qk_layer_stride_elements,
            arguments.tail_layer_stride_elements,
        ];
        let [qk_stride_arg, tail_stride_arg] = &mut strides;
        let mut dims = [
            arguments.indexer_query_head_count.get(),
            arguments.indexer_head_dim.get(),
            arguments.compress_ratio.get(),
            arguments.sequence_count.get(),
            arguments.layer_count.get(),
        ];
        let [
            indexer_query_heads_arg,
            indexer_head_dim_arg,
            compress_ratio_arg,
            sequence_count_arg,
            layer_count_arg,
        ] = &mut dims;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4SparseAttentionKernel::CommitQsaTailHistory,
                shape: GridAndBlockDimensions {
                    block_count_x: arguments.sequence_count.get(),
                    block_count_y: arguments.layer_count.get(),
                    threads_per_block: QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM,
                },
            },
            &mut [
                ptr::from_mut(qk_ptr).cast(),
                ptr::from_mut(tail_ptr).cast(),
                ptr::from_mut(slots_ptr).cast(),
                ptr::from_mut(starts_ptr).cast(),
                ptr::from_mut(counts_ptr).cast(),
                ptr::from_mut(past_ptr).cast(),
                ptr::from_mut(indexer_query_heads_arg).cast(),
                ptr::from_mut(indexer_head_dim_arg).cast(),
                ptr::from_mut(compress_ratio_arg).cast(),
                ptr::from_mut(qk_stride_arg).cast(),
                ptr::from_mut(tail_stride_arg).cast(),
                ptr::from_mut(sequence_count_arg).cast(),
                ptr::from_mut(layer_count_arg).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_compress_index_keys(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: CompressIndexKeys,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        arguments.validate()?;
        let mut epsilon = arguments.epsilon;
        let mut pointers = [
            arguments.index_qk_rows.device_pointer,
            arguments.key_norm_weight.device_pointer,
            arguments.rotary_inv_freq.device_pointer,
            arguments.compression_tail_states.device_pointer,
            arguments.compressed_key_pages.device_pointer,
            arguments.page_tables.device_pointer,
            arguments.sequence_slots.device_pointer,
            arguments.sequence_page_table_offsets.device_pointer,
            arguments.sequence_token_starts.device_pointer,
            arguments.sequence_token_counts.device_pointer,
            arguments.sequence_past_lengths.device_pointer,
        ];
        let [
            qk_ptr,
            k_norm_ptr,
            inv_freq_ptr,
            tail_ptr,
            comp_pages_ptr,
            page_tables_ptr,
            slots_ptr,
            pt_offsets_ptr,
            starts_ptr,
            counts_ptr,
            past_ptr,
        ] = &mut pointers;
        let mut dims = [
            arguments.indexer_query_head_count.get(),
            arguments.indexer_head_dim.get(),
            arguments.rotary_dim.get(),
            arguments.compress_ratio.get(),
            arguments.key_blocks_per_page.get(),
            arguments.compressed_key_page_stride_elements.get(),
            arguments.sequence_count.get(),
            u32::from(arguments.defer_tail_update),
            arguments.kv_position_offset,
        ];
        let [
            indexer_query_heads_arg,
            indexer_head_dim_arg,
            rotary_dim_arg,
            compress_ratio_arg,
            key_blocks_per_page_arg,
            compressed_key_page_stride_arg,
            sequence_count_arg,
            defer_tail_update_arg,
            kv_position_offset_arg,
        ] = &mut dims;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        let max_tokens_in_one_sequence = arguments
            .total_token_count
            .get()
            .saturating_sub(arguments.sequence_count.get())
            .saturating_add(1);
        let group_tiles_y = max_tokens_in_one_sequence
            .div_ceil(arguments.compress_ratio.get())
            .max(1);

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4SparseAttentionKernel::CompressIndexKeys,
                shape: GridAndBlockDimensions {
                    block_count_x: arguments.sequence_count.get(),
                    block_count_y: group_tiles_y,
                    threads_per_block: QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM,
                },
            },
            &mut [
                ptr::from_mut(qk_ptr).cast(),
                ptr::from_mut(k_norm_ptr).cast(),
                ptr::from_mut(inv_freq_ptr).cast(),
                (&raw mut epsilon).cast(),
                ptr::from_mut(tail_ptr).cast(),
                ptr::from_mut(comp_pages_ptr).cast(),
                ptr::from_mut(page_tables_ptr).cast(),
                ptr::from_mut(slots_ptr).cast(),
                ptr::from_mut(pt_offsets_ptr).cast(),
                ptr::from_mut(starts_ptr).cast(),
                ptr::from_mut(counts_ptr).cast(),
                ptr::from_mut(past_ptr).cast(),
                ptr::from_mut(indexer_query_heads_arg).cast(),
                ptr::from_mut(indexer_head_dim_arg).cast(),
                ptr::from_mut(rotary_dim_arg).cast(),
                ptr::from_mut(compress_ratio_arg).cast(),
                ptr::from_mut(key_blocks_per_page_arg).cast(),
                ptr::from_mut(compressed_key_page_stride_arg).cast(),
                ptr::from_mut(sequence_count_arg).cast(),
                ptr::from_mut(defer_tail_update_arg).cast(),
                ptr::from_mut(kv_position_offset_arg).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_kernel_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        planned: PlannedKernelLaunch<Qwen4SparseAttentionKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        self.kernels
            .launch_on_stream(device, stream, planned, kernel_parameters)
            .map_err(Qwen4SparseAttentionKernelsError::KernelNotRun)
    }

    fn launch_prepare_index_queries(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: PrepareIndexQueries,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        let total_heads = arguments.validate()?;
        let PrepareIndexQueries {
            index_qk_rows,
            query_norm_weight,
            rotary_inv_freq,
            token_positions,
            mut epsilon,
            indexer_query_head_count,
            indexer_head_dim,
            rotary_dim,
            token_count,
            prepared_indexer_queries,
        } = arguments;
        let mut pointers = [
            index_qk_rows.device_pointer,
            query_norm_weight.device_pointer,
            rotary_inv_freq.device_pointer,
            token_positions.device_pointer,
            prepared_indexer_queries.device_pointer,
        ];
        let [
            qk_ptr,
            q_norm_ptr,
            inv_freq_ptr,
            positions_ptr,
            prepared_queries_ptr,
        ] = &mut pointers;
        let mut dims = [
            indexer_query_head_count.get(),
            indexer_head_dim.get(),
            rotary_dim.get(),
            token_count.get(),
        ];
        let [
            indexer_query_heads_arg,
            indexer_head_dim_arg,
            rotary_dim_arg,
            token_count_arg,
        ] = &mut dims;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4SparseAttentionKernel::PrepareIndexQueries,
                shape: GridAndBlockDimensions {
                    block_count_x: total_heads,
                    block_count_y: 1,
                    threads_per_block: QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM,
                },
            },
            &mut [
                ptr::from_mut(qk_ptr).cast(),
                ptr::from_mut(q_norm_ptr).cast(),
                ptr::from_mut(inv_freq_ptr).cast(),
                ptr::from_mut(positions_ptr).cast(),
                (&raw mut epsilon).cast(),
                ptr::from_mut(indexer_query_heads_arg).cast(),
                ptr::from_mut(indexer_head_dim_arg).cast(),
                ptr::from_mut(rotary_dim_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                ptr::from_mut(prepared_queries_ptr).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_prepare_qkv_and_write_kv_pages(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: PrepareQkvAndWriteKvPages,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        let total_blocks = arguments.validate()?;
        let mut epsilon = arguments.epsilon;
        let mut pointers = [
            arguments.query_gate_rows.device_pointer,
            arguments.raw_keys.device_pointer,
            arguments.raw_values.device_pointer,
            arguments.query_norm_weight.device_pointer,
            arguments.key_norm_weight.device_pointer,
            arguments.rotary_inv_freq.device_pointer,
            arguments.page_tables.device_pointer,
            arguments.token_page_table_offsets.device_pointer,
            arguments.token_positions.device_pointer,
            arguments.prepared_queries.device_pointer,
            arguments.attention_gate_rows.device_pointer,
            arguments.key_pages.device_pointer,
            arguments.value_pages.device_pointer,
        ];
        let [
            q_gate_ptr,
            raw_keys_ptr,
            raw_values_ptr,
            q_norm_ptr,
            k_norm_ptr,
            inv_freq_ptr,
            page_tables_ptr,
            token_pt_offsets_ptr,
            token_positions_ptr,
            prepared_queries_ptr,
            gate_output_ptr,
            key_pages_ptr,
            value_pages_ptr,
        ] = &mut pointers;
        let mut dims = [
            arguments.query_head_count.get(),
            arguments.kv_head_count.get(),
            arguments.head_dim.get(),
            arguments.rotary_dim.get(),
            arguments.tokens_per_page.get(),
            arguments.kv_page_stride_elements.get(),
            arguments.token_count.get(),
            arguments.kv_position_offset,
        ];
        let [
            query_heads_arg,
            kv_heads_arg,
            head_dim_arg,
            rotary_dim_arg,
            tokens_per_page_arg,
            kv_page_stride_arg,
            token_count_arg,
            kv_position_offset_arg,
        ] = &mut dims;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4SparseAttentionKernel::PrepareQkvAndWriteKvPages,
                shape: GridAndBlockDimensions {
                    block_count_x: total_blocks,
                    block_count_y: 1,
                    threads_per_block: QWEN4_SPARSE_ATTENTION_MAX_HEAD_DIM,
                },
            },
            &mut [
                ptr::from_mut(q_gate_ptr).cast(),
                ptr::from_mut(raw_keys_ptr).cast(),
                ptr::from_mut(raw_values_ptr).cast(),
                ptr::from_mut(q_norm_ptr).cast(),
                ptr::from_mut(k_norm_ptr).cast(),
                ptr::from_mut(inv_freq_ptr).cast(),
                ptr::from_mut(page_tables_ptr).cast(),
                ptr::from_mut(token_pt_offsets_ptr).cast(),
                ptr::from_mut(token_positions_ptr).cast(),
                (&raw mut epsilon).cast(),
                ptr::from_mut(query_heads_arg).cast(),
                ptr::from_mut(kv_heads_arg).cast(),
                ptr::from_mut(head_dim_arg).cast(),
                ptr::from_mut(rotary_dim_arg).cast(),
                ptr::from_mut(tokens_per_page_arg).cast(),
                ptr::from_mut(kv_page_stride_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                ptr::from_mut(prepared_queries_ptr).cast(),
                ptr::from_mut(gate_output_ptr).cast(),
                ptr::from_mut(key_pages_ptr).cast(),
                ptr::from_mut(value_pages_ptr).cast(),
                ptr::from_mut(kv_position_offset_arg).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_prepare_qkv_and_write_kv_ring(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: PrepareQkvAndWriteKvRing,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        let total_blocks = arguments.validate()?;
        let mut epsilon = arguments.epsilon;
        let mut pointers = [
            arguments.query_gate_rows.device_pointer,
            arguments.raw_keys.device_pointer,
            arguments.raw_values.device_pointer,
            arguments.query_norm_weight.device_pointer,
            arguments.key_norm_weight.device_pointer,
            arguments.rotary_inv_freq.device_pointer,
            arguments.token_slots.device_pointer,
            arguments.token_positions.device_pointer,
            arguments.prepared_queries.device_pointer,
            arguments.attention_gate_rows.device_pointer,
            arguments.key_ring.device_pointer,
            arguments.value_ring.device_pointer,
        ];
        let [
            q_gate_ptr,
            raw_keys_ptr,
            raw_values_ptr,
            q_norm_ptr,
            k_norm_ptr,
            inv_freq_ptr,
            token_slots_ptr,
            token_positions_ptr,
            prepared_queries_ptr,
            gate_output_ptr,
            key_ring_ptr,
            value_ring_ptr,
        ] = &mut pointers;
        let mut dims = [
            arguments.query_head_count.get(),
            arguments.kv_head_count.get(),
            arguments.head_dim.get(),
            arguments.rotary_dim.get(),
            arguments.ring_capacity.get(),
            arguments.token_count.get(),
            arguments.kv_position_offset,
        ];
        let [
            query_heads_arg,
            kv_heads_arg,
            head_dim_arg,
            rotary_dim_arg,
            ring_capacity_arg,
            token_count_arg,
            kv_position_offset_arg,
        ] = &mut dims;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4SparseAttentionKernel::PrepareQkvAndWriteKvRing,
                shape: GridAndBlockDimensions {
                    block_count_x: total_blocks,
                    block_count_y: 1,
                    threads_per_block: QWEN4_SPARSE_ATTENTION_MAX_HEAD_DIM,
                },
            },
            &mut [
                ptr::from_mut(q_gate_ptr).cast(),
                ptr::from_mut(raw_keys_ptr).cast(),
                ptr::from_mut(raw_values_ptr).cast(),
                ptr::from_mut(q_norm_ptr).cast(),
                ptr::from_mut(k_norm_ptr).cast(),
                ptr::from_mut(inv_freq_ptr).cast(),
                ptr::from_mut(token_slots_ptr).cast(),
                ptr::from_mut(token_positions_ptr).cast(),
                (&raw mut epsilon).cast(),
                ptr::from_mut(query_heads_arg).cast(),
                ptr::from_mut(kv_heads_arg).cast(),
                ptr::from_mut(head_dim_arg).cast(),
                ptr::from_mut(rotary_dim_arg).cast(),
                ptr::from_mut(ring_capacity_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                ptr::from_mut(prepared_queries_ptr).cast(),
                ptr::from_mut(gate_output_ptr).cast(),
                ptr::from_mut(key_ring_ptr).cast(),
                ptr::from_mut(value_ring_ptr).cast(),
                ptr::from_mut(kv_position_offset_arg).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_score_and_select_key_blocks(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: ScoreAndSelectKeyBlocks,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        arguments.validate()?;
        let ScoreAndSelectKeyBlocks {
            prepared_indexer_queries,
            compressed_key_pages,
            page_tables,
            token_page_table_offsets,
            token_positions,
            indexer_query_head_count,
            indexer_head_dim,
            compress_ratio,
            key_block_budget,
            key_blocks_per_page,
            compressed_key_page_stride_elements,
            token_count,
            selected_key_block_counts,
            selected_key_block_indices,
            kv_position_offset,
            ..
        } = arguments;
        let mut pointers = [
            prepared_indexer_queries.device_pointer,
            compressed_key_pages.device_pointer,
            page_tables.device_pointer,
            token_page_table_offsets.device_pointer,
            token_positions.device_pointer,
            selected_key_block_counts.device_pointer,
            selected_key_block_indices.device_pointer,
        ];
        let [
            queries_ptr,
            comp_pages_ptr,
            page_tables_ptr,
            pt_offsets_ptr,
            positions_ptr,
            selected_counts_ptr,
            selected_indices_ptr,
        ] = &mut pointers;
        let mut dims = [
            indexer_query_head_count.get(),
            indexer_head_dim.get(),
            compress_ratio.get(),
            key_block_budget.get(),
            key_blocks_per_page.get(),
            compressed_key_page_stride_elements.get(),
            token_count.get(),
            kv_position_offset,
        ];
        let [
            indexer_query_heads_arg,
            indexer_head_dim_arg,
            compress_ratio_arg,
            key_block_budget_arg,
            key_blocks_per_page_arg,
            compressed_key_page_stride_arg,
            token_count_arg,
            kv_position_offset_arg,
        ] = &mut dims;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4SparseAttentionKernel::ScoreAndSelectKeyBlocks,
                shape: GridAndBlockDimensions {
                    block_count_x: token_count.get(),
                    block_count_y: 1,
                    threads_per_block: SCORE_SELECT_BLOCK_THREADS,
                },
            },
            &mut [
                ptr::from_mut(queries_ptr).cast(),
                ptr::from_mut(comp_pages_ptr).cast(),
                ptr::from_mut(page_tables_ptr).cast(),
                ptr::from_mut(pt_offsets_ptr).cast(),
                ptr::from_mut(positions_ptr).cast(),
                ptr::from_mut(indexer_query_heads_arg).cast(),
                ptr::from_mut(indexer_head_dim_arg).cast(),
                ptr::from_mut(compress_ratio_arg).cast(),
                ptr::from_mut(key_block_budget_arg).cast(),
                ptr::from_mut(key_blocks_per_page_arg).cast(),
                ptr::from_mut(compressed_key_page_stride_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                ptr::from_mut(selected_counts_ptr).cast(),
                ptr::from_mut(selected_indices_ptr).cast(),
                ptr::from_mut(kv_position_offset_arg).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_sparse_attend_and_gate(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: SparseAttendAndGate,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        let total_heads = arguments.validate()?;
        if arguments.uses_gqa8_split_k() {
            return self.launch_sparse_attend_gqa8_split_k(
                device,
                stream,
                arguments,
                total_heads,
                dependent_launch,
            );
        }

        let mut pointers = [
            arguments.prepared_queries.device_pointer,
            arguments.attention_gate_rows.device_pointer,
            arguments.key_pages.device_pointer,
            arguments.value_pages.device_pointer,
            arguments.page_tables.device_pointer,
            arguments.token_page_table_offsets.device_pointer,
            arguments.token_positions.device_pointer,
            arguments.selected_key_block_counts.device_pointer,
            arguments.selected_key_block_indices.device_pointer,
            arguments.attention_output.device_pointer,
        ];
        let [
            queries_ptr,
            gate_ptr,
            key_pages_ptr,
            value_pages_ptr,
            page_tables_ptr,
            pt_offsets_ptr,
            positions_ptr,
            selected_counts_ptr,
            selected_indices_ptr,
            output_ptr,
        ] = &mut pointers;
        let mut dims = [
            arguments.query_head_count.get(),
            arguments.kv_head_count.get(),
            arguments.head_dim.get(),
            arguments.compress_ratio.get(),
            arguments.key_block_budget.get(),
            arguments.tokens_per_page.get(),
            arguments.kv_page_stride_elements.get(),
            arguments.token_count.get(),
            arguments.kv_position_offset,
        ];
        let [
            query_heads_arg,
            kv_heads_arg,
            head_dim_arg,
            compress_ratio_arg,
            key_block_budget_arg,
            tokens_per_page_arg,
            kv_page_stride_arg,
            token_count_arg,
            kv_position_offset_arg,
        ] = &mut dims;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4SparseAttentionKernel::SparseAttendAndGate,
                shape: GridAndBlockDimensions {
                    block_count_x: total_heads,
                    block_count_y: 1,
                    threads_per_block: SPARSE_ATTEND_BLOCK_THREADS,
                },
            },
            &mut [
                ptr::from_mut(queries_ptr).cast(),
                ptr::from_mut(gate_ptr).cast(),
                ptr::from_mut(key_pages_ptr).cast(),
                ptr::from_mut(value_pages_ptr).cast(),
                ptr::from_mut(page_tables_ptr).cast(),
                ptr::from_mut(pt_offsets_ptr).cast(),
                ptr::from_mut(positions_ptr).cast(),
                ptr::from_mut(selected_counts_ptr).cast(),
                ptr::from_mut(selected_indices_ptr).cast(),
                ptr::from_mut(query_heads_arg).cast(),
                ptr::from_mut(kv_heads_arg).cast(),
                ptr::from_mut(head_dim_arg).cast(),
                ptr::from_mut(compress_ratio_arg).cast(),
                ptr::from_mut(key_block_budget_arg).cast(),
                ptr::from_mut(tokens_per_page_arg).cast(),
                ptr::from_mut(kv_page_stride_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                ptr::from_mut(output_ptr).cast(),
                ptr::from_mut(kv_position_offset_arg).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_sparse_attend_gqa8_split_k(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: SparseAttendAndGate,
        total_heads: u32,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        let total_kv_blocks = arguments
            .token_count
            .get()
            .saturating_mul(arguments.kv_head_count.get());
        let mut split_pointers = [
            arguments.prepared_queries.device_pointer,
            arguments.key_pages.device_pointer,
            arguments.value_pages.device_pointer,
            arguments.page_tables.device_pointer,
            arguments.token_page_table_offsets.device_pointer,
            arguments.token_positions.device_pointer,
            arguments.selected_key_block_counts.device_pointer,
            arguments.selected_key_block_indices.device_pointer,
            arguments.split_k_scratch.device_pointer,
        ];
        let [
            queries_ptr,
            key_pages_ptr,
            value_pages_ptr,
            page_tables_ptr,
            pt_offsets_ptr,
            positions_ptr,
            selected_counts_ptr,
            selected_indices_ptr,
            split_scratch_ptr,
        ] = &mut split_pointers;
        let mut split_dims = [
            arguments.query_head_count.get(),
            arguments.kv_head_count.get(),
            arguments.key_block_budget.get(),
            arguments.tokens_per_page.get(),
            arguments.kv_page_stride_elements.get(),
            arguments.token_count.get(),
            arguments.kv_position_offset,
        ];
        let [
            query_heads_arg,
            kv_heads_arg,
            key_block_budget_arg,
            tokens_per_page_arg,
            kv_page_stride_arg,
            token_count_arg,
            kv_position_offset_arg,
        ] = &mut split_dims;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4SparseAttentionKernel::SparseAttendGqa8SplitK,
                shape: GridAndBlockDimensions {
                    block_count_x: total_kv_blocks,
                    block_count_y: QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K,
                    threads_per_block: SPARSE_ATTEND_BLOCK_THREADS,
                },
            },
            &mut [
                ptr::from_mut(queries_ptr).cast(),
                ptr::from_mut(key_pages_ptr).cast(),
                ptr::from_mut(value_pages_ptr).cast(),
                ptr::from_mut(page_tables_ptr).cast(),
                ptr::from_mut(pt_offsets_ptr).cast(),
                ptr::from_mut(positions_ptr).cast(),
                ptr::from_mut(selected_counts_ptr).cast(),
                ptr::from_mut(selected_indices_ptr).cast(),
                ptr::from_mut(query_heads_arg).cast(),
                ptr::from_mut(kv_heads_arg).cast(),
                ptr::from_mut(key_block_budget_arg).cast(),
                ptr::from_mut(tokens_per_page_arg).cast(),
                ptr::from_mut(kv_page_stride_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                ptr::from_mut(split_scratch_ptr).cast(),
                ptr::from_mut(kv_position_offset_arg).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
        .and_then(|()| {
            self.launch_sparse_attend_split_k_reduce(
                device,
                stream,
                arguments,
                total_heads,
                dependent_launch,
            )
        })
    }

    fn launch_sparse_attend_split_k_reduce(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        SparseAttendAndGate {
            split_k_scratch,
            attention_gate_rows,
            attention_output,
            query_head_count,
            token_count,
            ..
        }: SparseAttendAndGate,
        total_heads: u32,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4SparseAttentionKernelsError> {
        let mut reduce_pointers = [
            split_k_scratch.device_pointer,
            attention_gate_rows.device_pointer,
            attention_output.device_pointer,
        ];
        let [reduce_scratch_ptr, gate_ptr, output_ptr] = &mut reduce_pointers;
        let mut reduce_dims = [query_head_count.get(), token_count.get()];
        let [reduce_query_heads_arg, reduce_token_count_arg] = &mut reduce_dims;
        let mut reduce_dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4SparseAttentionKernel::SparseAttendSplitKReduce,
                shape: GridAndBlockDimensions {
                    block_count_x: total_heads,
                    block_count_y: 1,
                    threads_per_block: SPARSE_ATTEND_BLOCK_THREADS,
                },
            },
            &mut [
                ptr::from_mut(reduce_scratch_ptr).cast(),
                ptr::from_mut(gate_ptr).cast(),
                ptr::from_mut(reduce_query_heads_arg).cast(),
                ptr::from_mut(reduce_token_count_arg).cast(),
                ptr::from_mut(output_ptr).cast(),
                (&raw mut reduce_dependent_launch_arg).cast(),
            ],
        )
    }
}
