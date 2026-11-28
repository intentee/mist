use std::num::NonZeroU32;

use mist_cuda_kernels::add_rms_norm_rows::AddRmsNormRows;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::rms_norm_rows::RmsNormRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::add_rms_norm_rows_output::AddRmsNormRowsOutput;
use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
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
    /// Returns [`CudaKernelsTestsError::DimensionExceedsUsize`] when the element count does not fit `usize`.
    pub fn seeded(
        row_count: NonZeroU32,
        column_count: NonZeroU32,
    ) -> Result<Self, CudaKernelsTestsError> {
        let element_count = usize::try_from(row_count.get().saturating_mul(column_count.get()))
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let scale_count = usize::try_from(column_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;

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
    /// Returns [`CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple`] when the rows do not round trip through BF16.
    pub fn bf16_operands(&self) -> Result<[Vec<f64>; 2], CudaKernelsTestsError> {
        Bf16Dtype
            .decode_to_f64(&Bf16Dtype.encode_from_f32(&self.residual_rows))
            .and_then(|residual| {
                Bf16Dtype
                    .decode_to_f64(&Bf16Dtype.encode_from_f32(&self.branch_rows))
                    .map(|branch| [residual, branch])
            })
            .ok_or(CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple)
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, of rows that are not BF16, or of a kernel that does not run.
    pub fn kernel_output(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<AddRmsNormRowsOutput, CudaKernelsTestsError> {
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
            .add_rms_norm_rows(AddRmsNormRows {
                residual_rows: *residual_rows,
                branch_rows: *branch_rows,
                norm: RmsNormRows {
                    input_rows: *sum_rows,
                    scale: *scale,
                    epsilon: f64::from(self.epsilon),
                    row_count: self.row_count,
                    column_count: self.column_count,
                    output_rows: *normalized_rows,
                },
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        let sum_bytes = case_device_memory.downloaded_bytes(&sum_rows)?;

        Ok(AddRmsNormRowsOutput {
            sum_rows: Bf16Dtype
                .decode_to_f32(&sum_bytes)
                .ok_or(CudaKernelsTestsError::DownloadedByteCountNotDtypeMultiple)?,
            normalized_rows: case_device_memory.downloaded(&normalized_rows, &Bf16Dtype)?,
        })
    }

    #[must_use]
    pub fn normalizing(&self, sum_rows: Vec<f32>) -> RmsNormRowsCase {
        RmsNormRowsCase {
            input_rows: sum_rows,
            scale: self.scale.clone(),
            epsilon: self.epsilon,
            row_count: self.row_count,
            column_count: self.column_count,
        }
    }
}
