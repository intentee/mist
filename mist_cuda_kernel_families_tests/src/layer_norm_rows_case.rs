use std::num::NonZeroU32;

use mist_cuda_normalization_kernels::layer_norm_rows::LayerNormRows;
use mist_cuda_normalization_kernels::normalization_kernels_error::NormalizationKernelsError;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_f64_vector_math::layer_norm::LayerNorm;

use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Debug)]
pub struct LayerNormRowsCase {
    pub input_rows: Vec<f32>,
    pub input_dtype: &'static dyn Dtype,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub epsilon: f64,
    pub row_count: NonZeroU32,
    pub column_count: NonZeroU32,
}

impl LayerNormRowsCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of a dimension that does not fit `usize`, or of a kernel that does not run.
    pub fn kernel_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        launch: impl FnOnce(LayerNormRows) -> Result<(), NormalizationKernelsError>,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let input_rows =
            case_device_memory.uploaded(&self.input_dtype.encode_from_f32(&self.input_rows))?;
        let weight = case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.weight))?;
        let bias = case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.bias))?;
        let output_rows = case_device_memory.allocated(
            self.input_rows
                .len()
                .checked_mul(size_of::<f32>())
                .ok_or(KernelFamiliesTestsError::OutputByteCountOverflow)?,
        )?;

        launch(LayerNormRows {
            input_rows: *input_rows,
            weight: *weight,
            bias: *bias,
            epsilon: self.epsilon,
            row_count: self.row_count,
            column_count: self.column_count,
            output_rows: *output_rows,
        })
        .map_err(KernelFamiliesTestsError::NormalizationKernelNotRun)?;

        case_device_memory.downloaded(&output_rows, &F32Dtype)
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of input rows that do not round trip through their dtype.
    pub fn output_magnitudes(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let width = f64::from(self.column_count.get());

        Ok(self
            .rounded_input_rows()?
            .chunks(self.weight.len())
            .flat_map(|row| {
                let mean = row.iter().sum::<f64>() / width;
                let mean_absolute_value = row.iter().map(|value| value.abs()).sum::<f64>() / width;
                let inverse_deviation =
                    (row.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / width
                        + self.epsilon)
                        .sqrt()
                        .recip();

                row.iter()
                    .zip(self.weight.iter().zip(&self.bias))
                    .map(|(value, (&weight, &bias))| {
                        (f64::from(weight.abs()) * inverse_deviation).mul_add(
                            2.0_f64.mul_add(mean_absolute_value, value.abs()),
                            f64::from(bias.abs()),
                        )
                    })
                    .collect::<Vec<f64>>()
            })
            .collect())
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of input rows that do not round trip through their dtype.
    pub fn reference_output_rows(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let norm = LayerNorm {
            weight: self
                .weight
                .iter()
                .map(|&weight| f64::from(weight))
                .collect(),
            bias: self.bias.iter().map(|&bias| f64::from(bias)).collect(),
            epsilon: self.epsilon,
            width: f64::from(self.column_count.get()),
        };

        Ok(self
            .rounded_input_rows()?
            .chunks(self.weight.len())
            .flat_map(|row| norm.normalize(row))
            .collect())
    }

    fn rounded_input_rows(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.input_dtype
            .decode_to_f64(&self.input_dtype.encode_from_f32(&self.input_rows))
            .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)
    }
}
