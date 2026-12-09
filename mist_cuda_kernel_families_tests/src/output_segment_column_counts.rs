use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::projection_output_segment::ProjectionOutputSegment;
use mist_cuda_dense_projection_kernels::projection_output_segments::ProjectionOutputSegments;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Debug)]
pub struct OutputSegmentColumnCounts {
    pub column_counts: Vec<NonZeroU32>,
}

impl OutputSegmentColumnCounts {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of segment widths whose sum does not fit `u32`.
    pub fn output_column_count(&self) -> Result<NonZeroU32, KernelFamiliesTestsError> {
        self.column_counts
            .iter()
            .try_fold(0_u32, |column_count, segment_column_count| {
                column_count.checked_add(segment_column_count.get())
            })
            .and_then(NonZeroU32::new)
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a segment byte count that overflows or of a segment count the kernels do not take.
    pub fn output_segments_in(
        &self,
        &CudaDeviceRegion {
            device_pointer: output_device_pointer,
            ..
        }: &CudaDeviceRegion,
        row_count: NonZeroU32,
    ) -> Result<ProjectionOutputSegments, KernelFamiliesTestsError> {
        let mut segment_byte_offset = 0_u64;
        let segments = self
            .column_counts
            .iter()
            .map(|&output_column_count| {
                let byte_count = Self::element_count(output_column_count, row_count)?
                    .checked_mul(size_of::<u16>())
                    .ok_or(KernelFamiliesTestsError::OutputByteCountOverflow)?;
                let output_rows = CudaDeviceRegion {
                    device_pointer: output_device_pointer.saturating_add(segment_byte_offset),
                    byte_count,
                };

                segment_byte_offset = segment_byte_offset.saturating_add(
                    u64::try_from(byte_count)
                        .map_err(KernelFamiliesTestsError::OutputSegmentByteCountExceedsU64)?,
                );

                Ok(ProjectionOutputSegment {
                    output_column_count,
                    output_rows,
                })
            })
            .collect::<Result<Vec<ProjectionOutputSegment>, KernelFamiliesTestsError>>()?;

        match *segments.as_slice() {
            [first, second] => Ok(ProjectionOutputSegments::Two([first, second])),
            [first, second, third, fourth] => Ok(ProjectionOutputSegments::Four([
                first, second, third, fourth,
            ])),
            _ => Err(KernelFamiliesTestsError::OutputSegmentCountUnsupported {
                segment_count: segments.len(),
            }),
        }
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a segment element count that does not fit `usize`.
    pub fn values_of_each_segment(
        &self,
        values: Vec<f64>,
        row_count: NonZeroU32,
    ) -> Result<Vec<Vec<f64>>, KernelFamiliesTestsError> {
        let mut values = values.into_iter();

        self.column_counts
            .iter()
            .map(|&segment_column_count| {
                Self::element_count(segment_column_count, row_count)
                    .map(|element_count| values.by_ref().take(element_count).collect())
            })
            .collect()
    }

    fn element_count(
        column_count: NonZeroU32,
        row_count: NonZeroU32,
    ) -> Result<usize, KernelFamiliesTestsError> {
        usize::try_from(column_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
            .and_then(|columns| {
                usize::try_from(row_count.get())
                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
                    .and_then(|rows| {
                        columns
                            .checked_mul(rows)
                            .ok_or(KernelFamiliesTestsError::OutputByteCountOverflow)
                    })
            })
    }
}
