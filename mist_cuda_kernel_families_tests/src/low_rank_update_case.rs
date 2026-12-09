use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_f64_transformer::dense_matrix::DenseMatrix;

use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::linear_rows_case::LinearRowsCase;
use crate::rounding_error_bound::RoundingErrorBound;

#[derive(Clone, Debug)]
pub struct LowRankUpdateCase {
    pub linear_rows_case: LinearRowsCase,
    pub low_rank_rows: Vec<f32>,
    pub up_weight: Vec<f32>,
    pub rank: NonZeroU32,
    pub scale: f64,
}

impl LowRankUpdateCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of operands that do not round trip, or of a rank or input width that does not fit `usize`.
    pub fn absolute_tolerances(
        &self,
        base_bound: RoundingErrorBound,
        update_bound: RoundingErrorBound,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let bf16_unit_roundoff = RoundingErrorBound::bf16_unit_roundoff();
        let f32_unit_roundoff = RoundingErrorBound::f32_unit_roundoff();
        let base_sums = self.linear_rows_case.sums_of_absolute_products()?;
        let update_sums = self.updates_of(f64::abs)?;
        let reference_output_rows = self.reference_output_rows()?;

        Ok(reference_output_rows
            .iter()
            .zip(base_sums.iter().zip(&update_sums))
            .map(|(reference_value, (base_sum, update_sum))| {
                let accumulated = self.scale.abs().mul_add(
                    update_bound.f32_dot_product_absolute_tolerance(*update_sum),
                    base_bound.f32_dot_product_absolute_tolerance(*base_sum),
                );
                let combined =
                    f32_unit_roundoff.mul_add(reference_value.abs() + accumulated, accumulated);

                bf16_unit_roundoff
                    .mul_add(reference_value.abs(), (1.0 + bf16_unit_roundoff) * combined)
            })
            .collect())
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a rank or input width that does not fit `usize`.
    pub fn each_row_alone(&self) -> Result<Vec<Self>, KernelFamiliesTestsError> {
        usize::try_from(self.rank.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
            .and_then(|rank| {
                self.linear_rows_case
                    .each_row_alone()
                    .map(|linear_rows_cases| {
                        linear_rows_cases
                            .into_iter()
                            .zip(self.low_rank_rows.chunks(rank))
                            .map(|(linear_rows_case, low_rank_row)| Self {
                                linear_rows_case,
                                low_rank_rows: low_rank_row.to_vec(),
                                ..self.clone()
                            })
                            .collect()
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of an output size that overflows or does not fit `usize`, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let low_rank_rows =
            case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.low_rank_rows))?;
        let up_weight = case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.up_weight))?;

        self.linear_rows_case
            .kernel_output_rows(case_device_memory, &Bf16Dtype, |linear_rows| {
                kernels
                    .dense_projection()
                    .low_rank_updated_linear_rows(
                        kernels.device(),
                        LowRankUpdatedLinearRows {
                            linear_rows,
                            low_rank_rows: *low_rank_rows,
                            up_weight: *up_weight,
                            rank: self.rank,
                            scale: self.scale,
                        },
                    )
                    .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
            })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of operands that do not round trip, or of a rank or input width that does not fit `usize`.
    pub fn reference_output_rows(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.linear_rows_case
            .reference_output_rows()
            .and_then(|base_rows| {
                self.updates_of(|value| value).map(|update_rows| {
                    base_rows
                        .iter()
                        .zip(update_rows)
                        .map(|(base, update)| self.scale.mul_add(update, *base))
                        .collect()
                })
            })
    }

    fn updates_of(&self, magnitude: fn(f64) -> f64) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        usize::try_from(self.rank.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
            .map(|rank| {
                let up_weight = DenseMatrix::from_row_major(
                    &self
                        .up_weight
                        .iter()
                        .map(|&value| magnitude(f64::from(value)))
                        .collect::<Vec<f64>>(),
                    rank,
                );

                self.low_rank_rows
                    .chunks(rank)
                    .flat_map(|low_rank_row| {
                        up_weight.multiply_vector(
                            &low_rank_row
                                .iter()
                                .map(|&value| magnitude(f64::from(value)))
                                .collect::<Vec<f64>>(),
                        )
                    })
                    .collect()
            })
    }
}
