use std::num::NonZeroU32;

use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_normalization_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::add_rms_norm_rows_output::AddRmsNormRowsOutput;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::rms_norm_rows_case::RmsNormRowsCase;

#[derive(Clone, Debug, PartialEq)]
pub struct AddRmsNormRowsCase {
    pub residual_rows: Vec<f32>,
    pub branch_rows: Vec<f32>,
    pub scale: Vec<f32>,
    pub epsilon: f32,
    pub row_count: NonZeroU32,
    pub column_count: NonZeroU32,
}

impl AddRmsNormRowsCase {
    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::DimensionExceedsUsize`] when the element count does not fit `usize`.
    pub fn seeded(
        row_count: NonZeroU32,
        column_count: NonZeroU32,
    ) -> Result<Self, KernelFamiliesTestsError> {
        let element_count = usize::try_from(row_count.get().saturating_mul(column_count.get()))
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let scale_count = usize::try_from(column_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;

        Ok(Self {
            residual_rows: (0_u16..)
                .take(element_count)
                .map(|index| f32::from(index.wrapping_mul(7919) % 2001) / 100.0 - 10.0)
                .collect(),
            branch_rows: (0_u16..)
                .take(element_count)
                .map(|index| f32::from(index.wrapping_mul(10_729) % 2003) / 2000.0 - 0.5)
                .collect(),
            scale: (0_u16..)
                .take(scale_count)
                .map(|index| 1.0 + f32::from(index % 7) / 8.0)
                .collect(),
            epsilon: 2.0_f32.powi(-20),
            row_count,
            column_count,
        })
    }

    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple`] when the rows do not round trip through BF16.
    pub fn bf16_operands(&self) -> Result<[Vec<f64>; 2], KernelFamiliesTestsError> {
        Bf16Dtype
            .decode_to_f64(&Bf16Dtype.encode_from_f32(&self.residual_rows))
            .and_then(|residual| {
                Bf16Dtype
                    .decode_to_f64(&Bf16Dtype.encode_from_f32(&self.branch_rows))
                    .map(|branch| [residual, branch])
            })
            .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of rows that are not BF16, or of a kernel that does not run.
    pub fn kernel_output(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<AddRmsNormRowsOutput, KernelFamiliesTestsError> {
        let residual_bytes = Bf16Dtype.encode_from_f32(&self.residual_rows);
        let scale_bytes: Vec<u8> = self
            .scale
            .iter()
            .flat_map(|scale| scale.to_le_bytes())
            .collect();
        let residual_rows = case_device_memory.uploaded(&residual_bytes)?;
        let branch_rows =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.branch_rows))?;
        let scale = case_device_memory.uploaded(&scale_bytes)?;
        let sum_rows = case_device_memory.allocated(residual_bytes.len())?;
        let normalized_rows = case_device_memory.allocated(residual_bytes.len())?;

        kernels
            .normalization()
            .add_rms_norm_rows(
                kernels.device(),
                AddRmsNormRows {
                    residual_rows: *residual_rows,
                    branch_rows: *branch_rows,
                    sum_rows: *sum_rows,
                    scale: *scale,
                    epsilon: f64::from(self.epsilon),
                    token_count: self.row_count,
                    column_count: self.column_count,
                    normalized_rows: *normalized_rows,
                },
            )
            .map_err(KernelFamiliesTestsError::NormalizationKernelNotRun)?;

        let sum_bytes = case_device_memory.downloaded_bytes(&sum_rows)?;

        Ok(AddRmsNormRowsOutput {
            sum_rows: Bf16Dtype
                .decode_to_f32(&sum_bytes)
                .ok_or(KernelFamiliesTestsError::DownloadedByteCountNotDtypeMultiple)?,
            normalized_rows: case_device_memory.downloaded(&normalized_rows, &Bf16Dtype)?,
        })
    }

    #[must_use]
    pub fn rms_norm_case_of(&self, sum_rows: Vec<f32>) -> RmsNormRowsCase {
        RmsNormRowsCase {
            input_rows: sum_rows,
            scale: self.scale.clone(),
            epsilon: self.epsilon,
            row_count: self.row_count,
            column_count: self.column_count,
        }
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated or written.
    pub fn uploaded_launch(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
    ) -> Result<AddRmsNormRows, KernelFamiliesTestsError> {
        let residual_bytes = Bf16Dtype.encode_from_f32(&self.residual_rows);
        let scale_bytes: Vec<u8> = self
            .scale
            .iter()
            .flat_map(|scale| scale.to_le_bytes())
            .collect();

        Ok(AddRmsNormRows {
            residual_rows: *case_device_memory.uploaded(&residual_bytes)?,
            branch_rows: *case_device_memory
                .uploaded(&Bf16Dtype.encode_from_f32(&self.branch_rows))?,
            sum_rows: *case_device_memory.allocated(residual_bytes.len())?,
            scale: *case_device_memory.uploaded(&scale_bytes)?,
            epsilon: f64::from(self.epsilon),
            token_count: self.row_count,
            column_count: self.column_count,
            normalized_rows: *case_device_memory.allocated(residual_bytes.len())?,
        })
    }
}
