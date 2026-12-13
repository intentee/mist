use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_dense_projection_kernels::nvfp4_linear_rows::Nvfp4LinearRows;
use mist_cuda_dense_projection_kernels::nvfp4_weight::Nvfp4Weight;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_projection_tile_shapes::constants::MMA_CHAIN_SEGMENT_COUNT;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_mma_reference::nvfp4_operand::Nvfp4Operand;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_nvfp4_seeded_operand_fixtures::nvfp4_rows::Nvfp4Rows;
use mist_split_mix64::split_mix64::SplitMix64;
use mist_synthetic_safetensors_shard::synthetic_value_source::SyntheticValueSource;

use crate::host_nvfp4_quantized_rows::HostNvfp4QuantizedRows;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::nvfp4_token_rows_case::Nvfp4TokenRowsCase;

#[derive(Clone, Debug)]
pub struct Nvfp4LinearRowsCase {
    pub token_rows: Nvfp4TokenRowsCase,
    pub weight: Nvfp4Rows,
    pub accumulator_scales: Vec<f32>,
    pub output_columns_per_accumulator_scale: NonZeroU32,
    pub output_column_count: NonZeroU32,
}

impl Nvfp4LinearRowsCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of dimensions that do not fit `usize`.
    pub fn seeded(
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        output_column_count: NonZeroU32,
    ) -> Result<Self, KernelFamiliesTestsError> {
        let input_global_scale = Nvfp4InputGlobalScale::of_global_scale(131.0);
        let weight_global_scale = 3.7_f32;
        let mut generator = SplitMix64::new(17);
        let input_element_count = usize::try_from(row_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
            .saturating_mul(
                usize::try_from(input_column_count.get())
                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?,
            );
        let row_bytes = Nvfp4RowBytes::of_input_columns(input_column_count)
            .ok_or(KernelFamiliesTestsError::Nvfp4InputColumnsNotWholeBlocks)?;

        Ok(Self {
            token_rows: Nvfp4TokenRowsCase {
                input_rows: (0..input_element_count)
                    .map(|_| generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive())
                    .collect(),
                row_count,
                row_bytes,
                input_global_scale,
            },
            weight: Nvfp4Rows::seeded(
                29,
                output_column_count.get(),
                row_bytes,
                weight_global_scale,
            ),
            accumulator_scales: vec![
                input_global_scale.accumulator_scale_with_weight_global_scale(weight_global_scale),
            ],
            output_columns_per_accumulator_scale: output_column_count,
            output_column_count,
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of sizes that overflow, or of a kernel that does not run.
    pub fn kernel_logit_output_bytes(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<u8>, KernelFamiliesTestsError> {
        let token_rows = self
            .token_rows
            .kernel_quantized_rows(case_device_memory, kernels)?;
        let packed_rows = case_device_memory.uploaded(&self.weight.packed_rows)?;
        let block_scale_rows = case_device_memory.uploaded(&self.weight.block_scale_rows)?;
        let accumulator_scales =
            case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.accumulator_scales))?;
        let output_rows = case_device_memory.allocated(
            usize::try_from(self.token_rows.row_count.get())
                .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
                .saturating_mul(
                    usize::try_from(self.output_column_count.get())
                        .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?,
                )
                .saturating_mul(size_of::<f32>()),
        )?;

        let stream = CudaStream::new(kernels.device())
            .map_err(KernelFamiliesTestsError::DeviceMemoryNotAllocated)?;
        let launch_result = kernels
            .dense_projection()
            .enqueue_on_stream(
                kernels.device(),
                &stream,
                &DenseProjectionLaunch::Nvfp4LogitRows(Nvfp4LinearRows {
                    input_rows: token_rows.regions(),
                    weight: Nvfp4Weight {
                        packed_rows: *packed_rows,
                        block_scale_rows: *block_scale_rows,
                    },
                    accumulator_scales: *accumulator_scales,
                    output_columns_per_accumulator_scale: self.output_columns_per_accumulator_scale,
                    row_count: self.token_rows.row_count,
                    input_row_bytes: self.token_rows.row_bytes,
                    output_column_count: self.output_column_count,
                    output_rows: *output_rows,
                }),
            )
            .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun);
        let sync_result = stream
            .synchronize(kernels.device())
            .map_err(KernelFamiliesTestsError::DeviceMemoryNotAllocated);
        let destroy_result = stream
            .destroy(kernels.device())
            .map_err(KernelFamiliesTestsError::DeviceMemoryNotAllocated);

        launch_result
            .and(sync_result)
            .and(destroy_result)
            .and_then(|()| case_device_memory.downloaded_bytes(&output_rows))
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of sizes that overflow, or of a kernel that does not run.
    pub fn kernel_output_bytes(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<u8>, KernelFamiliesTestsError> {
        let token_rows = self
            .token_rows
            .kernel_quantized_rows(case_device_memory, kernels)?;
        let packed_rows = case_device_memory.uploaded(&self.weight.packed_rows)?;
        let block_scale_rows = case_device_memory.uploaded(&self.weight.block_scale_rows)?;
        let accumulator_scales =
            case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.accumulator_scales))?;
        let output_rows = case_device_memory.allocated(
            usize::try_from(self.token_rows.row_count.get())
                .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
                .saturating_mul(
                    usize::try_from(self.output_column_count.get())
                        .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?,
                )
                .saturating_mul(size_of::<u16>()),
        )?;

        kernels
            .dense_projection()
            .nvfp4_linear_rows(
                kernels.device(),
                Nvfp4LinearRows {
                    input_rows: token_rows.regions(),
                    weight: Nvfp4Weight {
                        packed_rows: *packed_rows,
                        block_scale_rows: *block_scale_rows,
                    },
                    accumulator_scales: *accumulator_scales,
                    output_columns_per_accumulator_scale: self.output_columns_per_accumulator_scale,
                    row_count: self.token_rows.row_count,
                    input_row_bytes: self.token_rows.row_bytes,
                    output_column_count: self.output_column_count,
                    output_rows: *output_rows,
                },
            )
            .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)?;

        case_device_memory.downloaded_bytes(&output_rows)
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of rows the quantization or tensor-core emulation rejects or of dimensions that do not fit `usize`.
    pub fn tensor_core_logit_output_bytes(&self) -> Result<Vec<u8>, KernelFamiliesTestsError> {
        self.tensor_core_output_f32()
            .map(|output_rows| F32Dtype.encode_from_f32(&output_rows))
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of rows the quantization or tensor-core emulation rejects or of dimensions that do not fit `usize`.
    pub fn tensor_core_output_bytes(&self) -> Result<Vec<u8>, KernelFamiliesTestsError> {
        self.tensor_core_output_f32()
            .map(|output_rows| Bf16Dtype.encode_from_f32(&output_rows))
    }

    fn accumulator_scale_of_output_column(
        &self,
        output_column: usize,
    ) -> Result<f32, KernelFamiliesTestsError> {
        usize::try_from(self.output_columns_per_accumulator_scale.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
            .and_then(|output_columns_per_accumulator_scale| {
                output_column
                    .checked_div(output_columns_per_accumulator_scale)
                    .and_then(|scale_index| self.accumulator_scales.get(scale_index))
                    .copied()
                    .ok_or(
                        KernelFamiliesTestsError::AccumulatorScaleMissingForOutputColumn {
                            output_column,
                            scale_count: self.accumulator_scales.len(),
                            output_columns_per_accumulator_scale,
                        },
                    )
            })
    }

    fn tensor_core_output_f32(&self) -> Result<Vec<f32>, KernelFamiliesTestsError> {
        let HostNvfp4QuantizedRows {
            packed_code_rows,
            block_scale_rows,
        } = self.token_rows.emulated_quantized_rows()?;
        let segment_count = NonZeroUsize::try_from(MMA_CHAIN_SEGMENT_COUNT)
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let output_column_count = usize::try_from(self.output_column_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let packed_byte_count = self.token_rows.row_bytes.packed_byte_count();
        let block_scale_byte_count = self.token_rows.row_bytes.block_scale_byte_count();
        let packed_row_bytes = usize::try_from(packed_byte_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let block_scale_row_bytes = usize::try_from(block_scale_byte_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;

        packed_code_rows
            .chunks(packed_row_bytes)
            .zip(block_scale_rows.chunks(block_scale_row_bytes))
            .flat_map(|(input_codes, input_block_scales)| {
                self.weight
                    .packed_rows
                    .chunks(packed_row_bytes)
                    .zip(self.weight.block_scale_rows.chunks(block_scale_row_bytes))
                    .take(output_column_count)
                    .enumerate()
                    .map(
                        move |(output_column, (weight_codes, weight_block_scales))| {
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
                            .map_err(KernelFamiliesTestsError::TensorCoreEmulationRejected)
                            .and_then(|sum| {
                                self.accumulator_scale_of_output_column(output_column)
                                    .map(|accumulator_scale| accumulator_scale * sum)
                            })
                        },
                    )
            })
            .collect::<Result<Vec<f32>, KernelFamiliesTestsError>>()
    }
}
