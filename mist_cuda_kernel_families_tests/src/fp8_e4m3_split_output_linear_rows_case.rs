use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use mist_cuda_dense_projection_kernels::fp8_e4m3_weight::Fp8E4m3Weight;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;

use crate::device_fp8_e4m3_token_rows::DeviceFp8E4m3TokenRows;
use crate::fp8_e4m3_linear_rows_case::Fp8E4m3LinearRowsCase;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::output_segment_column_counts::OutputSegmentColumnCounts;
use crate::split_output_rows_and_launch_result::SplitOutputRowsAndLaunchResult;

#[derive(Clone, Debug)]
pub struct Fp8E4m3SplitOutputLinearRowsCase {
    pub projection: Fp8E4m3LinearRowsCase,
    pub segment_column_counts: OutputSegmentColumnCounts,
}

impl Fp8E4m3SplitOutputLinearRowsCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a generated value that does not fit its type or of segment widths whose sum does not fit `u32`.
    pub fn seeded(
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        segment_column_counts: OutputSegmentColumnCounts,
    ) -> Result<Self, KernelFamiliesTestsError> {
        segment_column_counts
            .output_column_count()
            .and_then(|output_column_count| {
                Fp8E4m3LinearRowsCase::seeded(row_count, input_column_count, output_column_count)
            })
            .map(|projection| Self {
                projection,
                segment_column_counts,
            })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of a width that does not fit `usize`, or of a kernel that does not run.
    pub fn each_segment_alone_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<Vec<f64>>, KernelFamiliesTestsError> {
        let input_column_count = usize::try_from(self.projection.input_column_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let mut weight_rows = self.projection.weight_codes.chunks(input_column_count);
        let mut output_channel_scales = self.projection.output_channel_scales.iter();

        self.segment_column_counts
            .column_counts
            .iter()
            .map(|&segment_column_count| {
                let segment_rows = usize::try_from(segment_column_count.get())
                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;

                Fp8E4m3LinearRowsCase {
                    weight_codes: weight_rows
                        .by_ref()
                        .take(segment_rows)
                        .flatten()
                        .copied()
                        .collect(),
                    output_channel_scales: output_channel_scales
                        .by_ref()
                        .take(segment_rows)
                        .copied()
                        .collect(),
                    output_column_count: segment_column_count,
                    ..self.projection.clone()
                }
                .kernel_output_rows(case_device_memory, kernels)
            })
            .collect()
    }

    /// # Errors
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of a segment count the kernels do not take, or of a kernel that does not run.
    pub fn split_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<Vec<f64>>, KernelFamiliesTestsError> {
        self.split_output_rows_of_launch(case_device_memory, kernels, |launch| {
            kernels
                .dense_projection()
                .fp8_e4m3_split_output_linear_rows(kernels.device(), launch)
                .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
        })
        .map(|SplitOutputRowsAndLaunchResult { segment_rows, .. }| segment_rows)
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of a segment count the kernels do not take, or the error of the launch.
    pub fn split_output_rows_of_launch<TLaunchResult>(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
        launch: impl FnOnce(
            Fp8E4m3SplitOutputLinearRows,
        ) -> Result<TLaunchResult, KernelFamiliesTestsError>,
    ) -> Result<SplitOutputRowsAndLaunchResult<TLaunchResult>, KernelFamiliesTestsError> {
        let DeviceFp8E4m3TokenRows {
            code_rows,
            token_scales,
        } = self
            .projection
            .device_rows_quantized_by_kernel(case_device_memory, kernels)?;
        let weight_code_rows = case_device_memory.uploaded(&self.projection.weight_codes)?;
        let output_channel_scales = case_device_memory
            .uploaded(&F32Dtype.encode_from_f32(&self.projection.output_channel_scales))?;
        let output = case_device_memory.allocated(
            self.projection
                .element_byte_count(self.projection.output_column_count, size_of::<u16>())?,
        )?;
        let launch_result = launch(Fp8E4m3SplitOutputLinearRows {
            input_rows: Fp8E4m3ActivationRowsAndRowScales {
                code_rows: *code_rows,
                row_scales: *token_scales,
            },
            weight: Fp8E4m3Weight {
                code_rows: *weight_code_rows,
                output_channel_scales: *output_channel_scales,
            },
            row_count: self.projection.row_count,
            input_column_count: self.projection.input_column_count,
            output_segments: self
                .segment_column_counts
                .output_segments_in(&output, self.projection.row_count)?,
        })?;

        self.segment_column_counts
            .values_of_each_segment(
                case_device_memory.downloaded(&output, &Bf16Dtype)?,
                self.projection.row_count,
            )
            .map(|segment_rows| SplitOutputRowsAndLaunchResult {
                segment_rows,
                launch_result,
            })
    }
}
