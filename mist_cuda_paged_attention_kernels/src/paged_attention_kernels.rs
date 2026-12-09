use std::ffi::c_void;
use std::num::NonZeroU32;
use std::ptr;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;

use crate::attend_heads::AttendHeads;
use crate::attention_key_splits::AttentionKeySplits;
use crate::derive_rotary_cosines_and_sines::DeriveRotaryCosinesAndSines;
use crate::kv_cells::KvCells;
use crate::normalize_and_rotate_attention_heads::NormalizeAndRotateAttentionHeads;
use crate::paged_attention_kernel::PagedAttentionKernel;
use crate::paged_attention_kernels_error::PagedAttentionKernelsError;
use crate::paged_attention_launch::PagedAttentionLaunch;
use crate::sigmoid_gate_elements::SigmoidGateElements;
use crate::token_key_ranges::TokenKeyRanges;
use crate::write_kv_cells::WriteKvCells;

#[derive(Debug)]
pub struct PagedAttentionKernels {
    kernels: LoadedCudaKernelFamily<PagedAttentionKernel>,
}

impl PagedAttentionKernels {
    /// # Errors
    ///
    /// Returns the [`PagedAttentionKernelsError`] of kernels that cannot be loaded.
    pub fn load(device: &CudaDevice) -> Result<Self, PagedAttentionKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(PagedAttentionKernelsError::KernelsNotLoaded)
    }

    /// # Errors
    ///
    /// Returns the [`PagedAttentionKernelsError`] of a head shape the launch cannot take, of query heads that do not divide among the key-value heads, of a buffer too small for its tokens, slots or page table, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a page table entry or slot past its buffer.
    pub fn attend_heads(
        &self,
        device: &CudaDevice,
        attend_heads: &AttendHeads,
    ) -> Result<(), PagedAttentionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &PagedAttentionLaunch::AttendHeads(*attend_heads),
        )
    }

    /// # Errors
    ///
    /// Returns the [`PagedAttentionKernelsError`] of rotated pairs past the block limit, of a buffer too small for its positions, frequencies, cosines or sines, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn derive_rotary_cosines_and_sines(
        &self,
        device: &CudaDevice,
        derive_rotary_cosines_and_sines: DeriveRotaryCosinesAndSines,
    ) -> Result<(), PagedAttentionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &PagedAttentionLaunch::DeriveRotaryCosinesAndSines(derive_rotary_cosines_and_sines),
        )
    }

    /// Queues a validated launch on the device's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`PagedAttentionKernelsError`] of a kernel that cannot be launched.
    pub fn launch(
        &self,
        device: &CudaDevice,
        launch: &PagedAttentionLaunch,
        planned: PlannedKernelLaunch<PagedAttentionKernel>,
    ) -> Result<(), PagedAttentionKernelsError> {
        match *launch {
            PagedAttentionLaunch::AttendHeads(arguments) => {
                self.launch_attend_heads(device, &arguments, planned)
            }
            PagedAttentionLaunch::DeriveRotaryCosinesAndSines(arguments) => {
                self.launch_derive_rotary_cosines_and_sines(device, arguments, planned)
            }
            PagedAttentionLaunch::NormalizeAndRotateAttentionHeads(arguments) => {
                self.launch_normalize_and_rotate_attention_heads(device, arguments, planned)
            }
            PagedAttentionLaunch::SigmoidGateElements(arguments) => {
                self.launch_sigmoid_gate_elements(device, arguments, planned)
            }
            PagedAttentionLaunch::WriteKvCells(arguments) => {
                self.launch_write_kv_cells(device, arguments, planned)
            }
        }
    }

    /// # Errors
    ///
    /// Returns the [`PagedAttentionKernelsError`] of head columns or rotated pairs past the launch limits, of rotated columns past a head, of head counts past u32, of a buffer too small for its heads, norm scales, positions or frequencies, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn normalize_and_rotate_attention_heads(
        &self,
        device: &CudaDevice,
        normalize_and_rotate_attention_heads: NormalizeAndRotateAttentionHeads,
    ) -> Result<(), PagedAttentionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &PagedAttentionLaunch::NormalizeAndRotateAttentionHeads(
                normalize_and_rotate_attention_heads,
            ),
        )
    }

    /// # Errors
    ///
    /// Returns the [`PagedAttentionKernelsError`] of a buffer too small for its elements, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn sigmoid_gate_elements(
        &self,
        device: &CudaDevice,
        sigmoid_gate_elements: SigmoidGateElements,
    ) -> Result<(), PagedAttentionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &PagedAttentionLaunch::SigmoidGateElements(sigmoid_gate_elements),
        )
    }

    /// # Errors
    ///
    /// Returns the [`PagedAttentionKernelsError`] of a module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), PagedAttentionKernelsError> {
        self.kernels
            .unload(device)
            .map_err(PagedAttentionKernelsError::KernelsNotUnloaded)
    }

    /// # Errors
    ///
    /// Returns the [`PagedAttentionKernelsError`] of a buffer too small for its tokens or slots, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a token slot past the slots.
    pub fn write_kv_cells(
        &self,
        device: &CudaDevice,
        write_kv_cells: WriteKvCells,
    ) -> Result<(), PagedAttentionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &PagedAttentionLaunch::WriteKvCells(write_kv_cells),
        )
    }

    fn launch_attend_heads(
        &self,
        device: &CudaDevice,
        &AttendHeads {
            queries,
            query_head_count,
            token_count,
            query_tiles,
            kv_cells:
                KvCells {
                    key_cells,
                    value_cells,
                    kv_page_count,
                    elements_per_kv_page,
                    tokens_per_page,
                    key_value_head_count,
                    head_dimension,
                    element,
                },
            token_key_ranges:
                TokenKeyRanges {
                    page_table,
                    page_table_entry_count,
                    token_page_table_offsets,
                    token_positions,
                },
            scale,
            key_splits:
                AttentionKeySplits {
                    partial_weighted_values,
                    partial_score_maxima,
                    partial_weight_sums,
                    fold_counters,
                    token_key_split_offsets,
                    key_split_thread_blocks_per_token,
                    ..
                },
            output,
            ..
        }: &AttendHeads,
        planned: PlannedKernelLaunch<PagedAttentionKernel>,
    ) -> Result<(), PagedAttentionKernelsError> {
        let mut queries_pointer = queries.device_pointer;
        let mut key_cells_pointer = key_cells.device_pointer;
        let mut value_cells_pointer = value_cells.device_pointer;
        let mut page_table_pointer = page_table.device_pointer;
        let mut page_table_entry_count_argument = page_table_entry_count.get();
        let mut token_page_table_offsets_pointer = token_page_table_offsets.device_pointer;
        let mut token_positions_pointer = token_positions.device_pointer;
        let mut query_tiles_pointer = query_tiles.device_pointer;
        let mut token_count_argument = token_count.get();
        let mut tokens_per_page_argument = tokens_per_page.get();
        let mut kv_page_count_argument = kv_page_count.get();
        let mut elements_per_kv_page_argument = elements_per_kv_page.get();
        let mut query_head_count_argument = query_head_count.get();
        let mut key_value_head_count_argument = key_value_head_count.get();
        let mut head_column_count_argument = head_dimension.get();
        let mut scale_argument = scale;
        let mut partial_weighted_values_pointer = partial_weighted_values.device_pointer;
        let mut partial_score_maxima_pointer = partial_score_maxima.device_pointer;
        let mut partial_weight_sums_pointer = partial_weight_sums.device_pointer;
        let mut fold_counters_pointer = fold_counters.device_pointer;
        let mut token_key_split_offsets_pointer = token_key_split_offsets.device_pointer;
        let mut key_split_count_argument = key_split_thread_blocks_per_token.get();
        let mut output_pointer = output.device_pointer;
        let mut cache_scale_pointers = element.scale_device_pointers();
        let mut kernel_parameters: Vec<*mut c_void> = vec![
            (&raw mut queries_pointer).cast(),
            (&raw mut key_cells_pointer).cast(),
            (&raw mut value_cells_pointer).cast(),
        ];

        kernel_parameters.extend(
            cache_scale_pointers
                .iter_mut()
                .map(|pointer| ptr::from_mut(pointer).cast::<c_void>()),
        );
        kernel_parameters.extend([
            (&raw mut page_table_pointer).cast(),
            (&raw mut page_table_entry_count_argument).cast(),
            (&raw mut token_page_table_offsets_pointer).cast(),
            (&raw mut token_positions_pointer).cast(),
            (&raw mut query_tiles_pointer).cast(),
            (&raw mut token_count_argument).cast(),
            (&raw mut tokens_per_page_argument).cast(),
            (&raw mut kv_page_count_argument).cast(),
            (&raw mut elements_per_kv_page_argument).cast(),
            (&raw mut query_head_count_argument).cast(),
            (&raw mut key_value_head_count_argument).cast(),
            (&raw mut head_column_count_argument).cast(),
            (&raw mut scale_argument).cast(),
            (&raw mut partial_weighted_values_pointer).cast(),
            (&raw mut partial_score_maxima_pointer).cast(),
            (&raw mut partial_weight_sums_pointer).cast(),
            (&raw mut fold_counters_pointer).cast(),
            (&raw mut token_key_split_offsets_pointer).cast(),
            (&raw mut key_split_count_argument).cast(),
            (&raw mut output_pointer).cast(),
        ]);

        self.launch_kernel(device, planned, &mut kernel_parameters)
    }

    fn launch_derive_rotary_cosines_and_sines(
        &self,
        device: &CudaDevice,
        DeriveRotaryCosinesAndSines {
            positions,
            inverse_frequencies,
            rotated_pair_count,
            rotary_cosines,
            rotary_sines,
            ..
        }: DeriveRotaryCosinesAndSines,
        planned: PlannedKernelLaunch<PagedAttentionKernel>,
    ) -> Result<(), PagedAttentionKernelsError> {
        let mut positions_pointer = positions.device_pointer;
        let mut inverse_frequencies_pointer = inverse_frequencies.device_pointer;
        let mut rotated_pair_count = rotated_pair_count.get();
        let mut rotary_cosines_pointer = rotary_cosines.device_pointer;
        let mut rotary_sines_pointer = rotary_sines.device_pointer;

        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut positions_pointer).cast(),
                (&raw mut inverse_frequencies_pointer).cast(),
                (&raw mut rotated_pair_count).cast(),
                (&raw mut rotary_cosines_pointer).cast(),
                (&raw mut rotary_sines_pointer).cast(),
            ],
        )
    }

    fn launch_element_pair(
        &self,
        device: &CudaDevice,
        [first, second, output]: [CudaDeviceRegion; 3],
        element_count: NonZeroU32,
        planned: PlannedKernelLaunch<PagedAttentionKernel>,
    ) -> Result<(), PagedAttentionKernelsError> {
        let element_count = element_count.get();
        let mut first_pointer = first.device_pointer;
        let mut second_pointer = second.device_pointer;
        let mut element_count_argument = element_count;
        let mut output_pointer = output.device_pointer;

        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut first_pointer).cast(),
                (&raw mut second_pointer).cast(),
                (&raw mut element_count_argument).cast(),
                (&raw mut output_pointer).cast(),
            ],
        )
    }

    fn launch_kernel(
        &self,
        device: &CudaDevice,
        planned: PlannedKernelLaunch<PagedAttentionKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), PagedAttentionKernelsError> {
        self.kernels
            .launch(device, planned, kernel_parameters)
            .map_err(PagedAttentionKernelsError::KernelNotRun)
    }

    fn launch_normalize_and_rotate_attention_heads(
        &self,
        device: &CudaDevice,
        NormalizeAndRotateAttentionHeads {
            query_heads,
            key_heads,
            rotary_cosines,
            rotary_sines,
            head_column_count,
            rotated_pair_count,
            ..
        }: NormalizeAndRotateAttentionHeads,
        planned: PlannedKernelLaunch<PagedAttentionKernel>,
    ) -> Result<(), PagedAttentionKernelsError> {
        let mut query_input_rows_pointer = query_heads.input_rows.device_pointer;
        let mut key_input_rows_pointer = key_heads.input_rows.device_pointer;
        let mut query_scale_pointer = query_heads.scale.device_pointer;
        let mut key_scale_pointer = key_heads.scale.device_pointer;
        let mut query_epsilon = query_heads.epsilon;
        let mut key_epsilon = key_heads.epsilon;
        let mut rotary_cosines_pointer = rotary_cosines.device_pointer;
        let mut rotary_sines_pointer = rotary_sines.device_pointer;
        let mut query_head_count = query_heads.head_count.get();
        let mut key_value_head_count = key_heads.head_count.get();
        let mut head_column_count = head_column_count.get();
        let mut rotated_pair_count = rotated_pair_count.get();
        let mut query_output_rows_pointer = query_heads.output_rows.device_pointer;
        let mut key_output_rows_pointer = key_heads.output_rows.device_pointer;

        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut query_input_rows_pointer).cast(),
                (&raw mut key_input_rows_pointer).cast(),
                (&raw mut query_scale_pointer).cast(),
                (&raw mut key_scale_pointer).cast(),
                (&raw mut query_epsilon).cast(),
                (&raw mut key_epsilon).cast(),
                (&raw mut rotary_cosines_pointer).cast(),
                (&raw mut rotary_sines_pointer).cast(),
                (&raw mut query_head_count).cast(),
                (&raw mut key_value_head_count).cast(),
                (&raw mut head_column_count).cast(),
                (&raw mut rotated_pair_count).cast(),
                (&raw mut query_output_rows_pointer).cast(),
                (&raw mut key_output_rows_pointer).cast(),
            ],
        )
    }

    fn launch_sigmoid_gate_elements(
        &self,
        device: &CudaDevice,
        SigmoidGateElements {
            values,
            gates,
            element_count,
            output,
        }: SigmoidGateElements,
        planned: PlannedKernelLaunch<PagedAttentionKernel>,
    ) -> Result<(), PagedAttentionKernelsError> {
        self.launch_element_pair(device, [values, gates, output], element_count, planned)
    }

    fn launch_write_kv_cells(
        &self,
        device: &CudaDevice,
        WriteKvCells {
            new_keys,
            new_values,
            kv_cells:
                KvCells {
                    key_cells,
                    value_cells,
                    kv_page_count,
                    elements_per_kv_page,
                    tokens_per_page,
                    element,
                    ..
                },
            token_key_ranges:
                TokenKeyRanges {
                    page_table,
                    page_table_entry_count,
                    token_page_table_offsets,
                    token_positions,
                },
            ..
        }: WriteKvCells,
        planned: PlannedKernelLaunch<PagedAttentionKernel>,
    ) -> Result<(), PagedAttentionKernelsError> {
        let mut new_keys_pointer = new_keys.device_pointer;
        let mut new_values_pointer = new_values.device_pointer;
        let mut page_table_pointer = page_table.device_pointer;
        let mut page_table_entry_count_argument = page_table_entry_count.get();
        let mut token_page_table_offsets_pointer = token_page_table_offsets.device_pointer;
        let mut token_positions_pointer = token_positions.device_pointer;
        let mut tokens_per_page_argument = tokens_per_page.get();
        let mut kv_page_count_argument = kv_page_count.get();
        let mut elements_per_kv_page_argument = elements_per_kv_page.get();
        let mut key_cells_pointer = key_cells.device_pointer;
        let mut value_cells_pointer = value_cells.device_pointer;
        let mut cache_scale_pointers = element.scale_device_pointers();
        let mut kernel_parameters: Vec<*mut c_void> = vec![
            (&raw mut new_keys_pointer).cast(),
            (&raw mut new_values_pointer).cast(),
            (&raw mut page_table_pointer).cast(),
            (&raw mut page_table_entry_count_argument).cast(),
            (&raw mut token_page_table_offsets_pointer).cast(),
            (&raw mut token_positions_pointer).cast(),
            (&raw mut tokens_per_page_argument).cast(),
            (&raw mut kv_page_count_argument).cast(),
            (&raw mut elements_per_kv_page_argument).cast(),
            (&raw mut key_cells_pointer).cast(),
            (&raw mut value_cells_pointer).cast(),
        ];

        kernel_parameters.extend(
            cache_scale_pointers
                .iter_mut()
                .map(|pointer| ptr::from_mut(pointer).cast::<c_void>()),
        );

        self.launch_kernel(device, planned, &mut kernel_parameters)
    }

    fn validate_then_launch_and_await(
        &self,
        device: &CudaDevice,
        launch: &PagedAttentionLaunch,
    ) -> Result<(), PagedAttentionKernelsError> {
        let planned = launch.planned_launch(launch.fixed_launch_shape());

        launch
            .validate()
            .and_then(|()| self.launch(device, launch, planned))
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(PagedAttentionKernelsError::KernelNotRun)
            })
    }
}
