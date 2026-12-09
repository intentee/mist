use std::num::NonZeroU32;

use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_normalization_kernels::rms_norm_rows::RmsNormRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_f64_transformer::rms_norm::RmsNorm;

use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Debug, PartialEq)]
pub struct RmsNormRowsCase {
    pub input_rows: Vec<f32>,
    pub scale: Vec<f32>,
    pub epsilon: f32,
    pub row_count: NonZeroU32,
    pub column_count: NonZeroU32,
}

impl RmsNormRowsCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let input_bytes = Bf16Dtype.encode_from_f32(&self.input_rows);
        let scale_bytes: Vec<u8> = self
            .scale
            .iter()
            .flat_map(|scale| scale.to_le_bytes())
            .collect();

        case_device_memory
            .uploaded(&input_bytes)
            .and_then(|input_rows| {
                case_device_memory.uploaded(&scale_bytes).and_then(|scale| {
                    case_device_memory
                        .allocated(input_bytes.len())
                        .and_then(|output_rows| {
                            kernels
                                .normalization()
                                .rms_norm_rows(
                                    kernels.device(),
                                    RmsNormRows {
                                        input_rows: *input_rows,
                                        scale: *scale,
                                        epsilon: f64::from(self.epsilon),
                                        token_count: self.row_count,
                                        column_count: self.column_count,
                                        output_rows: *output_rows,
                                    },
                                )
                                .map_err(KernelFamiliesTestsError::NormalizationKernelNotRun)
                                .and_then(|()| {
                                    case_device_memory.downloaded(&output_rows, &Bf16Dtype)
                                })
                        })
                })
            })
    }

    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple`] when the input rows do not round trip through BF16.
    pub fn reference_output_rows(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let norm = RmsNorm {
            weight: self.scale.iter().map(|&scale| f64::from(scale)).collect(),
            epsilon: f64::from(self.epsilon),
        };

        Bf16Dtype
            .decode_to_f64(&Bf16Dtype.encode_from_f32(&self.input_rows))
            .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)
            .map(|input_rows| {
                input_rows
                    .chunks(self.scale.len())
                    .flat_map(|row| norm.normalize(row))
                    .collect()
            })
    }
}
