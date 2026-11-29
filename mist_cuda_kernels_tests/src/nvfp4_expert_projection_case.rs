use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_kernels::constants::MMA_CHAIN_SEGMENT_COUNT;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::nvfp4_expert_input_rows::Nvfp4ExpertInputRows;
use mist_cuda_kernels::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use mist_cuda_kernels::nvfp4_expert_weights::Nvfp4ExpertWeights;
use mist_cuda_kernels::quantize_nvfp4_grouped_rows::QuantizeNvfp4GroupedRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_mma_reference::nvfp4_operand::Nvfp4Operand;
use mist_nvfp4_reference::nvfp4_rows::Nvfp4Rows;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_nvfp4_token_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_token_quantization::nvfp4_token_row::Nvfp4TokenRow;
use mist_split_mix64::split_mix64::SplitMix64;
use mist_synthetic_safetensors_shard::synthetic_value_source::SyntheticValueSource;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::expert_assignments_case::ExpertAssignmentsCase;
use crate::grouped_expert_assignments::GroupedExpertAssignments;
use crate::host_nvfp4_quantized_rows::HostNvfp4QuantizedRows;
use crate::kernel_and_emulated_outputs::KernelAndEmulatedOutputs;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::nvfp4_quantized_row_allocations::Nvfp4QuantizedRowAllocations;
use crate::nvfp4_token_rows_case::Nvfp4TokenRowsCase;

#[derive(Clone, Debug)]
pub struct Nvfp4ExpertProjectionCase {
    pub assignments: ExpertAssignmentsCase,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
    pub output_columns_per_accumulator_scale: NonZeroU32,
}

impl Nvfp4ExpertProjectionCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, of rows the quantization or tensor-core emulation rejects, of dimensions that do not fit, or of a kernel that does not run.
    pub fn kernel_and_emulated_outputs_of_gathered_token_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<KernelAndEmulatedOutputs, CudaKernelsTestsError> {
        let token_rows = Nvfp4TokenRowsCase {
            input_rows: self.seeded_rows(self.assignments.token_count, 59)?,
            row_count: self.assignments.token_count,
            column_count: self.input_column_count,
            input_global_scale: Nvfp4InputGlobalScale::of_global_scale(131.0),
        };
        let grouped = self
            .assignments
            .kernel_grouped_assignments(case_device_memory, kernels)?;
        let quantized_token_rows = token_rows.kernel_quantized_rows(case_device_memory, kernels)?;
        let HostNvfp4QuantizedRows {
            packed_code_rows,
            block_scale_rows,
        } = token_rows.emulated_quantized_rows()?;
        let Nvfp4RowBytes {
            packed_byte_count,
            block_scale_byte_count,
        } = self.row_bytes()?;
        let gathered = |rows: &[u8], row_byte_count: NonZeroU32| {
            usize::try_from(row_byte_count.get())
                .map_err(CudaKernelsTestsError::DimensionExceedsUsize)
                .and_then(|row_byte_count| {
                    self.assignments
                        .reference_grouped_row_token_indices()
                        .into_iter()
                        .map(|token| {
                            usize::try_from(token)
                                .ok()
                                .and_then(|token| rows.chunks(row_byte_count).nth(token))
                                .ok_or(CudaKernelsTestsError::TokenOutsideTheCase { token })
                        })
                        .collect::<Result<Vec<&[u8]>, CudaKernelsTestsError>>()
                        .map(|gathered_rows| gathered_rows.concat())
                })
        };

        self.kernel_and_emulated_outputs(
            case_device_memory,
            kernels,
            &grouped,
            Nvfp4ExpertInputRows::TokenRows {
                token_rows: quantized_token_rows.regions(),
                token_count: self.assignments.token_count,
                grouped_row_token_indices: *grouped.grouped_row_token_indices,
            },
            &vec![token_rows.input_global_scale; self.expert_count()?],
            &HostNvfp4QuantizedRows {
                packed_code_rows: gathered(&packed_code_rows, packed_byte_count)?,
                block_scale_rows: gathered(&block_scale_rows, block_scale_byte_count)?,
            },
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, of rows the quantization or tensor-core emulation rejects, of dimensions that do not fit, or of a kernel that does not run.
    pub fn kernel_and_emulated_outputs_of_grouped_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<KernelAndEmulatedOutputs, CudaKernelsTestsError> {
        let assignment_count = self.assignment_count()?;
        let expert_input_global_scales = (0..self.assignments.routing.expert_count.get())
            .map(|expert| {
                u16::try_from(expert)
                    .map_err(CudaKernelsTestsError::CaseKeyDimensionExceedsU16)
                    .map(|expert| {
                        Nvfp4InputGlobalScale::of_global_scale(
                            7.0_f32.mul_add(f32::from(expert), 131.0),
                        )
                    })
            })
            .collect::<Result<Vec<Nvfp4InputGlobalScale>, CudaKernelsTestsError>>()?;
        let grouped_inputs = self.seeded_rows(assignment_count, 53)?;
        let grouped = self
            .assignments
            .kernel_grouped_assignments(case_device_memory, kernels)?;
        let input_rows =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&grouped_inputs))?;
        let input_global_scales = case_device_memory.uploaded(
            &F32Dtype.encode_from_f32(
                &expert_input_global_scales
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
        let quantized_rows = self.allocated_input_rows(case_device_memory, assignment_count)?;

        kernels
            .quantize_nvfp4_grouped_rows(QuantizeNvfp4GroupedRows {
                input_rows: *input_rows,
                column_count: self.input_column_count,
                expert_input_global_scales: *input_global_scales,
                routing: self.assignments.routing,
                expert_tiles: grouped.expert_tiles(),
                assignment_count,
                quantized_rows: quantized_rows.regions(),
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        let grouped_experts = self.assignments.reference_grouped_experts();
        let input_columns = usize::try_from(self.input_column_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let emulated_inputs = Bf16Dtype
            .decode_to_f32(&Bf16Dtype.encode_from_f32(&grouped_inputs))
            .ok_or(CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple)?
            .chunks(input_columns)
            .zip(&grouped_experts)
            .map(|(row, &expert)| {
                usize::try_from(expert)
                    .ok()
                    .and_then(|expert| expert_input_global_scales.get(expert))
                    .ok_or(CudaKernelsTestsError::ExpertOutsideTheCase { expert })
                    .and_then(|&input_global_scale| {
                        Nvfp4TokenRow::quantized(row, input_global_scale)
                            .map_err(CudaKernelsTestsError::Nvfp4TokenQuantizationRejected)
                    })
            })
            .collect::<Result<Vec<Nvfp4TokenRow>, CudaKernelsTestsError>>()?;

        self.kernel_and_emulated_outputs(
            case_device_memory,
            kernels,
            &grouped,
            Nvfp4ExpertInputRows::GroupedRows(quantized_rows.regions()),
            &expert_input_global_scales,
            &HostNvfp4QuantizedRows {
                packed_code_rows: emulated_inputs
                    .iter()
                    .flat_map(|Nvfp4TokenRow { packed_codes, .. }| packed_codes.clone())
                    .collect(),
                block_scale_rows: emulated_inputs
                    .iter()
                    .flat_map(
                        |Nvfp4TokenRow {
                             block_scale_codes, ..
                         }| block_scale_codes.clone(),
                    )
                    .collect(),
            },
        )
    }

    fn allocated_input_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        row_count: NonZeroU32,
    ) -> Result<Nvfp4QuantizedRowAllocations, CudaKernelsTestsError> {
        let Nvfp4RowBytes {
            packed_byte_count,
            block_scale_byte_count,
        } = self.row_bytes()?;
        let row_count = usize::try_from(row_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let allocated_rows = |row_byte_count: NonZeroU32| {
            usize::try_from(row_byte_count.get())
                .map_err(CudaKernelsTestsError::DimensionExceedsUsize)
                .and_then(|row_byte_count| {
                    case_device_memory.allocated(row_count.saturating_mul(row_byte_count))
                })
        };

        Ok(Nvfp4QuantizedRowAllocations {
            packed_code_rows: allocated_rows(packed_byte_count)?,
            block_scale_rows: allocated_rows(block_scale_byte_count)?,
        })
    }

    fn assignment_count(&self) -> Result<NonZeroU32, CudaKernelsTestsError> {
        u32::try_from(self.assignments.token_experts.len())
            .map_err(CudaKernelsTestsError::CaseKeyDimensionExceedsU32)
            .and_then(|assignment_count| {
                NonZeroU32::new(assignment_count)
                    .ok_or(CudaKernelsTestsError::ElementCountNotNonZeroU32)
            })
    }

    fn emulated_output_bytes(
        &self,
        HostNvfp4QuantizedRows {
            packed_code_rows,
            block_scale_rows,
        }: &HostNvfp4QuantizedRows,
        expert_weights: &[Vec<Nvfp4Rows>],
        accumulator_scales: &[f32],
    ) -> Result<Vec<u8>, CudaKernelsTestsError> {
        let Nvfp4RowBytes {
            packed_byte_count,
            block_scale_byte_count,
        } = self.row_bytes()?;
        let [packed_row_bytes, block_scale_row_bytes] = [packed_byte_count, block_scale_byte_count]
            .map(|row_byte_count| usize::try_from(row_byte_count.get()));
        let packed_row_bytes =
            packed_row_bytes.map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let block_scale_row_bytes =
            block_scale_row_bytes.map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let segment_count = NonZeroUsize::try_from(MMA_CHAIN_SEGMENT_COUNT)
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let grouped_experts = self.assignments.reference_grouped_experts();

        packed_code_rows
            .chunks(packed_row_bytes)
            .zip(block_scale_rows.chunks(block_scale_row_bytes))
            .zip(&grouped_experts)
            .map(|((input_codes, input_block_scales), &expert)| {
                let expert_index = usize::try_from(expert)
                    .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
                let weights = expert_weights
                    .get(expert_index)
                    .ok_or(CudaKernelsTestsError::ExpertOutsideTheCase { expert })?;

                weights
                    .iter()
                    .zip(
                        accumulator_scales
                            .iter()
                            .skip(expert_index.saturating_mul(weights.len())),
                    )
                    .flat_map(
                        |(
                            Nvfp4Rows {
                                packed_rows,
                                block_scale_rows,
                                ..
                            },
                            &accumulator_scale,
                        )| {
                            packed_rows
                                .chunks(packed_row_bytes)
                                .zip(block_scale_rows.chunks(block_scale_row_bytes))
                                .map(move |(weight_codes, weight_block_scales)| {
                                    Nvfp4Operand {
                                        packed_codes: input_codes,
                                        block_scale_codes: input_block_scales,
                                    }
                                    .mma_dot_product(
                                        Nvfp4Operand {
                                            packed_codes: weight_codes,
                                            block_scale_codes: weight_block_scales,
                                        },
                                        segment_count,
                                    )
                                    .map(|sum| accumulator_scale * sum)
                                    .map_err(CudaKernelsTestsError::TensorCoreEmulationRejected)
                                })
                        },
                    )
                    .collect::<Result<Vec<f32>, CudaKernelsTestsError>>()
            })
            .collect::<Result<Vec<Vec<f32>>, CudaKernelsTestsError>>()
            .map(|output_rows| Bf16Dtype.encode_from_f32(&output_rows.concat()))
    }

    fn expert_count(&self) -> Result<usize, CudaKernelsTestsError> {
        usize::try_from(self.assignments.routing.expert_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)
    }

    fn expert_weights(&self) -> Result<Vec<Vec<Nvfp4Rows>>, CudaKernelsTestsError> {
        let row_bytes = self.row_bytes()?;

        (0..self.assignments.routing.expert_count.get())
            .map(|expert| {
                (0..self.output_column_count.get() / self.output_columns_per_accumulator_scale)
                    .map(|projection| {
                        u16::try_from(expert)
                            .and_then(|expert| {
                                u16::try_from(projection).map(|projection| {
                                    0.25_f32.mul_add(f32::from(projection), 2.5 + f32::from(expert))
                                })
                            })
                            .map_err(CudaKernelsTestsError::CaseKeyDimensionExceedsU16)
                            .map(|weight_global_scale| {
                                Nvfp4Rows::seeded(
                                    u64::from(expert)
                                        .saturating_mul(8)
                                        .saturating_add(u64::from(projection))
                                        .saturating_add(61),
                                    self.output_columns_per_accumulator_scale.get(),
                                    row_bytes,
                                    weight_global_scale,
                                )
                            })
                    })
                    .collect()
            })
            .collect()
    }

    fn kernel_and_emulated_outputs(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
        grouped: &GroupedExpertAssignments,
        input_rows: Nvfp4ExpertInputRows<NonZeroU32>,
        expert_input_global_scales: &[Nvfp4InputGlobalScale],
        emulated_input_rows: &HostNvfp4QuantizedRows,
    ) -> Result<KernelAndEmulatedOutputs, CudaKernelsTestsError> {
        let expert_weights = self.expert_weights()?;
        let accumulator_scales: Vec<f32> = expert_input_global_scales
            .iter()
            .zip(&expert_weights)
            .flat_map(|(input_global_scale, weights)| {
                weights.iter().map(|Nvfp4Rows { global_scale, .. }| {
                    input_global_scale.accumulator_scale_with_weight_global_scale(*global_scale)
                })
            })
            .collect();
        let packed_rows = case_device_memory.uploaded(
            &expert_weights
                .iter()
                .flatten()
                .flat_map(|Nvfp4Rows { packed_rows, .. }| packed_rows.clone())
                .collect::<Vec<u8>>(),
        )?;
        let block_scale_rows = case_device_memory.uploaded(
            &expert_weights
                .iter()
                .flatten()
                .flat_map(
                    |Nvfp4Rows {
                         block_scale_rows, ..
                     }| block_scale_rows.clone(),
                )
                .collect::<Vec<u8>>(),
        )?;
        let accumulator_scale_values =
            case_device_memory.uploaded(&F32Dtype.encode_from_f32(&accumulator_scales))?;
        let output_rows = case_device_memory.allocated(
            self.assignments
                .token_experts
                .len()
                .saturating_mul(
                    usize::try_from(self.output_column_count.get())
                        .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?,
                )
                .saturating_mul(size_of::<u16>()),
        )?;

        kernels
            .nvfp4_expert_linear_rows(Nvfp4ExpertLinearRows {
                input_rows,
                weights: Nvfp4ExpertWeights {
                    packed_rows: *packed_rows,
                    block_scale_rows: *block_scale_rows,
                    accumulator_scales: *accumulator_scale_values,
                    output_columns_per_accumulator_scale: self.output_columns_per_accumulator_scale,
                },
                routing: self.assignments.routing,
                expert_tiles: grouped.expert_tiles(),
                assignment_count: self.assignment_count()?,
                input_column_count: self.input_column_count,
                output_column_count: self.output_column_count,
                output_rows: *output_rows,
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        Ok(KernelAndEmulatedOutputs {
            kernel_output_bytes: case_device_memory.downloaded_bytes(&output_rows)?,
            emulated_output_bytes: self.emulated_output_bytes(
                emulated_input_rows,
                &expert_weights,
                &accumulator_scales,
            )?,
        })
    }

    fn row_bytes(&self) -> Result<Nvfp4RowBytes, CudaKernelsTestsError> {
        Nvfp4RowBytes::of_input_columns(self.input_column_count)
            .ok_or(CudaKernelsTestsError::Nvfp4InputColumnsNotWholeBlocks)
    }

    fn seeded_rows(
        &self,
        row_count: NonZeroU32,
        seed: u64,
    ) -> Result<Vec<f32>, CudaKernelsTestsError> {
        let mut generator = SplitMix64::new(seed);
        let element_count = usize::try_from(row_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?
            .saturating_mul(
                usize::try_from(self.input_column_count.get())
                    .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?,
            );

        Ok((0..element_count)
            .map(|_| generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive())
            .collect())
    }
}
