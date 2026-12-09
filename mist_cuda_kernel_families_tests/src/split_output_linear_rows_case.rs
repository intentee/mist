use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::split_output_linear_rows::SplitOutputLinearRows;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::linear_rows_case::LinearRowsCase;
use crate::output_segment_column_counts::OutputSegmentColumnCounts;

#[derive(Clone, Debug)]
pub struct SplitOutputLinearRowsCase {
    pub projection: LinearRowsCase,
    pub segment_column_counts: OutputSegmentColumnCounts,
}

impl SplitOutputLinearRowsCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a generated value that does not fit `u16` or of segment widths whose sum does not fit `u32`.
    pub fn seeded(
        row_count: NonZeroU32,
        segment_column_counts: OutputSegmentColumnCounts,
    ) -> Result<Self, KernelFamiliesTestsError> {
        segment_column_counts
            .output_column_count()
            .and_then(|output_column_count| {
                LinearRowsCase::seeded(
                    &Bf16Dtype,
                    &Bf16Dtype,
                    row_count,
                    NonZeroU32::MIN.saturating_add(1511),
                    output_column_count,
                )
            })
            .map(|projection| Self {
                projection,
                segment_column_counts,
            })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn each_segment_alone_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<Vec<f64>>, KernelFamiliesTestsError> {
        let input_column_count = usize::try_from(self.projection.input_column_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let mut weight_rows = self.projection.weight.chunks(input_column_count);

        self.segment_column_counts
            .column_counts
            .iter()
            .map(|&segment_column_count| {
                let segment_weight: Vec<f32> = weight_rows
                    .by_ref()
                    .take(
                        usize::try_from(segment_column_count.get())
                            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?,
                    )
                    .flatten()
                    .copied()
                    .collect();

                LinearRowsCase {
                    weight: segment_weight,
                    output_column_count: segment_column_count,
                    ..self.projection.clone()
                }
                .kernel_output_rows(
                    case_device_memory,
                    &Bf16Dtype,
                    |linear_rows| {
                        kernels
                            .dense_projection()
                            .linear_rows(kernels.device(), linear_rows)
                            .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
                    },
                )
            })
            .collect()
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of a segment count the kernels do not take, or of a kernel that does not run.
    pub fn split_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<Vec<f64>>, KernelFamiliesTestsError> {
        self.split_output_rows_launched_by(case_device_memory, |split_output_linear_rows| {
            kernels
                .dense_projection()
                .split_output_linear_rows(kernels.device(), split_output_linear_rows)
                .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of a segment count the kernels do not take, or of a launch that does not run.
    pub fn split_output_rows_launched_by(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        launch: impl FnOnce(SplitOutputLinearRows) -> Result<(), KernelFamiliesTestsError>,
    ) -> Result<Vec<Vec<f64>>, KernelFamiliesTestsError> {
        let input_rows =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.projection.input_rows))?;
        let weight =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.projection.weight))?;
        let output = case_device_memory.allocated(
            usize::try_from(self.projection.row_count.get())
                .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
                .saturating_mul(
                    usize::try_from(self.projection.output_column_count.get())
                        .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?,
                )
                .saturating_mul(size_of::<u16>()),
        )?;

        launch(SplitOutputLinearRows {
            input_rows: *input_rows,
            weight: *weight,
            row_count: self.projection.row_count,
            input_column_count: self.projection.input_column_count,
            output_segments: self
                .segment_column_counts
                .output_segments_in(&output, self.projection.row_count)?,
        })?;

        self.segment_column_counts.values_of_each_segment(
            case_device_memory.downloaded(&output, &Bf16Dtype)?,
            self.projection.row_count,
        )
    }
}
