use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::projection_output_segment::ProjectionOutputSegment;
use mist_cuda_kernels::split_output_linear_rows::SplitOutputLinearRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::linear_rows_case::LinearRowsCase;

#[derive(Clone, Debug)]
pub struct SplitOutputLinearRowsCase {
    pub projection: LinearRowsCase,
    pub segment_column_counts: Vec<NonZeroU32>,
}

impl SplitOutputLinearRowsCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of a generated value that does not fit `u16` or of segment widths whose sum does not fit `u32`.
    pub fn seeded(
        row_count: NonZeroU32,
        segment_column_counts: Vec<NonZeroU32>,
    ) -> Result<Self, CudaKernelsTestsError> {
        segment_column_counts
            .iter()
            .try_fold(0_u32, |column_count, segment_column_count| {
                column_count.checked_add(segment_column_count.get())
            })
            .and_then(NonZeroU32::new)
            .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)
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
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn each_segment_alone_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<Vec<Vec<f64>>, CudaKernelsTestsError> {
        let input_column_count = usize::try_from(self.projection.input_column_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let mut weight_rows = self.projection.weight.chunks(input_column_count);

        self.segment_column_counts
            .iter()
            .map(|&segment_column_count| {
                let segment_weight: Vec<f32> = weight_rows
                    .by_ref()
                    .take(
                        usize::try_from(segment_column_count.get())
                            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?,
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
                    |linear_rows| kernels.linear_rows(linear_rows),
                )
            })
            .collect()
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn split_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<Vec<Vec<f64>>, CudaKernelsTestsError> {
        let input_rows =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.projection.input_rows))?;
        let weight =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.projection.weight))?;
        let row_count = self.projection.row_count.get() as usize;
        let output = case_device_memory.allocated(
            row_count
                .saturating_mul(self.projection.output_column_count.get() as usize)
                .saturating_mul(size_of::<u16>()),
        )?;
        let mut segment_byte_offset = 0_u64;
        let output_segments = self
            .segment_column_counts
            .iter()
            .map(|&output_column_count| {
                let byte_count = row_count
                    .saturating_mul(output_column_count.get() as usize)
                    .saturating_mul(size_of::<u16>());
                let output_rows = CudaDeviceRegion {
                    device_pointer: output.device_pointer.saturating_add(segment_byte_offset),
                    byte_count,
                };

                segment_byte_offset = segment_byte_offset.saturating_add(byte_count as u64);

                ProjectionOutputSegment {
                    output_column_count,
                    output_rows,
                }
            });
        let output_segments = output_segments
            .collect::<Vec<ProjectionOutputSegment>>()
            .try_into()
            .map_err(|segments: Vec<ProjectionOutputSegment>| {
                CudaKernelsTestsError::OutputSegmentCountNotSplitOutputSegmentCount {
                    segment_count: segments.len(),
                }
            })?;

        kernels
            .split_output_linear_rows(SplitOutputLinearRows {
                input_rows: *input_rows,
                weight: *weight,
                row_count: self.projection.row_count,
                input_column_count: self.projection.input_column_count,
                output_segments,
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        let output_values = case_device_memory.downloaded(&output, &Bf16Dtype)?;
        let mut values = output_values.into_iter();

        Ok(self
            .segment_column_counts
            .iter()
            .map(|segment_column_count| {
                values
                    .by_ref()
                    .take((segment_column_count.get() as usize).saturating_mul(row_count))
                    .collect()
            })
            .collect())
    }
}
