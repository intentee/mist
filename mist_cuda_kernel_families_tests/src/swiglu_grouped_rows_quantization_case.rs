use std::num::NonZeroU32;

use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_routed_experts_kernels::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;
use mist_cuda_swiglu_kernels::swiglu_rows::SwigluRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_activation_quantization::nvfp4_token_row::Nvfp4TokenRow;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_split_mix64::split_mix64::SplitMix64;
use mist_synthetic_safetensors_shard::synthetic_value_source::SyntheticValueSource;

use crate::expert_assignments_case::ExpertAssignmentsCase;
use crate::kernel_and_emulated_outputs::KernelAndEmulatedOutputs;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::nvfp4_quantized_row_allocations::Nvfp4QuantizedRowAllocations;

#[derive(Clone, Debug)]
pub struct SwigluGroupedRowsQuantizationCase {
    pub assignments: ExpertAssignmentsCase,
    pub row_bytes: Nvfp4RowBytes,
    pub expert_input_global_scales: Vec<Nvfp4InputGlobalScale>,
}

impl SwigluGroupedRowsQuantizationCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of rows the quantization rejects, of dimensions that do not fit, or of a kernel that does not run.
    pub fn fused_and_unfused_quantized_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<KernelAndEmulatedOutputs, KernelFamiliesTestsError> {
        let assignment_count = u32::try_from(self.assignments.token_experts.len())
            .map_err(KernelFamiliesTestsError::CaseKeyDimensionExceedsU32)
            .and_then(|assignment_count| {
                NonZeroU32::new(assignment_count)
                    .ok_or(KernelFamiliesTestsError::ElementCountNotNonZeroU32)
            })?;
        let grouped = self
            .assignments
            .kernel_grouped_assignments(case_device_memory, kernels)?;
        let rows = case_device_memory
            .uploaded(&Bf16Dtype.encode_from_f32(&self.gate_and_up_rows(assignment_count)?))?;
        let expert_input_global_scales = case_device_memory.uploaded(
            &F32Dtype.encode_from_f32(
                &self
                    .expert_input_global_scales
                    .iter()
                    .flat_map(
                        |&Nvfp4InputGlobalScale {
                             global_scale,
                             reciprocal_global_scale,
                         }| [global_scale, reciprocal_global_scale],
                    )
                    .collect::<Vec<f32>>(),
            ),
        )?;
        let column_count = self.row_bytes.columns();
        let packed_byte_count = self.row_bytes.packed_byte_count();
        let block_scale_byte_count = self.row_bytes.block_scale_byte_count();
        let row_column_count = column_count
            .checked_add(column_count.get())
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let gate_and_up_columns = |first_column: u32| TokenRowColumns {
            rows: *rows,
            row_column_count,
            first_column,
        };
        let assignment_rows_of = |row_element_count: NonZeroU32| {
            usize::try_from(
                assignment_count
                    .get()
                    .saturating_mul(row_element_count.get()),
            )
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
        };
        let element_count = assignment_rows_of(column_count)?;
        let swiglu_rows =
            case_device_memory.allocated(element_count.saturating_mul(size_of::<u16>()))?;
        let quantized_rows = Nvfp4QuantizedRowAllocations {
            packed_code_rows: case_device_memory
                .allocated(assignment_rows_of(packed_byte_count)?)?,
            block_scale_rows: case_device_memory
                .allocated(assignment_rows_of(block_scale_byte_count)?)?,
        };

        kernels
            .swiglu()
            .swiglu_rows(
                kernels.device(),
                SwigluRows {
                    gate: gate_and_up_columns(0),
                    up: gate_and_up_columns(column_count.get()),
                    token_count: assignment_count,
                    column_count,
                    output_rows: *swiglu_rows,
                },
            )
            .map_err(KernelFamiliesTestsError::SwigluKernelNotRun)
            .and_then(|()| {
                kernels
                    .routed_experts()
                    .swiglu_and_quantize_nvfp4_grouped_rows(
                        kernels.device(),
                        SwigluAndQuantizeNvfp4GroupedRows {
                            gate: gate_and_up_columns(0),
                            up: gate_and_up_columns(column_count.get()),
                            row_bytes: self.row_bytes,
                            expert_down_input_global_scales: *expert_input_global_scales,
                            routing: self.assignments.routing,
                            expert_tiles: grouped.expert_tiles(),
                            assignment_count,
                            quantized_rows: quantized_rows.regions(),
                        },
                    )
                    .map_err(KernelFamiliesTestsError::RoutedExpertsKernelNotRun)
            })?;

        Ok(KernelAndEmulatedOutputs {
            kernel_output_bytes: [
                case_device_memory.downloaded_bytes(&quantized_rows.packed_code_rows)?,
                case_device_memory.downloaded_bytes(&quantized_rows.block_scale_rows)?,
            ]
            .concat(),
            emulated_output_bytes: self
                .host_quantized_bytes(&case_device_memory.downloaded_bytes(&swiglu_rows)?)?,
        })
    }

    fn gate_and_up_rows(
        &self,
        assignment_count: NonZeroU32,
    ) -> Result<Vec<f32>, KernelFamiliesTestsError> {
        let mut generator = SplitMix64::new(61);
        let column_count = usize::try_from(self.row_bytes.columns().get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let row_count = usize::try_from(assignment_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;

        Ok((0..row_count)
            .flat_map(|_| {
                let gate_values: Vec<f32> = (0..column_count)
                    .map(|_| {
                        generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive() * 8.0
                    })
                    .collect();
                let up_values: Vec<f32> = (0..column_count)
                    .map(|_| generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive())
                    .collect();

                [gate_values, up_values].concat()
            })
            .collect())
    }

    fn host_quantized_bytes(
        &self,
        swiglu_row_bytes: &[u8],
    ) -> Result<Vec<u8>, KernelFamiliesTestsError> {
        let column_count = usize::try_from(self.row_bytes.columns().get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let host_rows = Bf16Dtype
            .decode_to_f32(swiglu_row_bytes)
            .ok_or(KernelFamiliesTestsError::DownloadedByteCountNotDtypeMultiple)?
            .chunks(column_count)
            .zip(self.assignments.reference_grouped_experts())
            .map(|(row, expert)| {
                usize::try_from(expert)
                    .ok()
                    .and_then(|expert| self.expert_input_global_scales.get(expert))
                    .ok_or(KernelFamiliesTestsError::ExpertOutsideTheCase { expert })
                    .and_then(|&input_global_scale| {
                        Nvfp4TokenRow::quantized(row, input_global_scale)
                            .map_err(KernelFamiliesTestsError::Nvfp4TokenQuantizationRejected)
                    })
            })
            .collect::<Result<Vec<Nvfp4TokenRow>, KernelFamiliesTestsError>>()?;

        Ok([
            host_rows
                .iter()
                .flat_map(|Nvfp4TokenRow { packed_codes, .. }| packed_codes.clone())
                .collect::<Vec<u8>>(),
            host_rows
                .iter()
                .flat_map(
                    |Nvfp4TokenRow {
                         block_scale_codes, ..
                     }| block_scale_codes.clone(),
                )
                .collect::<Vec<u8>>(),
        ]
        .concat())
    }
}
