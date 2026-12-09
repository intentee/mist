use mist_cuda_dense_projection_kernels::affine_rows::AffineRows;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::linear_rows_case::LinearRowsCase;

#[derive(Clone, Debug)]
pub struct AffineRowsCase {
    pub projection: LinearRowsCase,
    pub bias: Vec<f32>,
}

impl AffineRowsCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of an input width that does not fit `usize`.
    pub fn each_row_alone(&self) -> Result<Vec<Self>, CudaKernelsTestsError> {
        self.projection.each_row_alone().map(|projections| {
            projections
                .into_iter()
                .map(|projection| Self {
                    projection,
                    bias: self.bias.clone(),
                })
                .collect()
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, of an output size that overflows, or of a kernel that does not run.
    pub fn kernel_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        let bias = case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.bias))?;

        self.projection
            .kernel_output_rows(case_device_memory, &F32Dtype, |projection| {
                kernels
                    .dense_projection()
                    .f32_affine_rows(
                        kernels.device(),
                        AffineRows {
                            projection,
                            bias: *bias,
                        },
                    )
                    .map_err(CudaKernelsTestsError::DenseProjectionKernelNotRun)
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of inputs or weights that do not round trip through their dtypes, or of an input width that does not fit `usize`.
    pub fn reference_output_rows(&self) -> Result<Vec<f64>, CudaKernelsTestsError> {
        Ok(self.with_bias(&self.projection.reference_output_rows()?, f64::from))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of inputs or weights that do not round trip through their dtypes, or of an input width that does not fit `usize`.
    pub fn sums_of_absolute_terms(&self) -> Result<Vec<f64>, CudaKernelsTestsError> {
        Ok(
            self.with_bias(&self.projection.sums_of_absolute_products()?, |bias| {
                f64::from(bias.abs())
            }),
        )
    }

    fn with_bias(&self, rows: &[f64], bias_term: impl Fn(f32) -> f64) -> Vec<f64> {
        rows.chunks(self.bias.len())
            .flat_map(|row| {
                row.iter()
                    .zip(&self.bias)
                    .map(|(value, &bias)| value + bias_term(bias))
                    .collect::<Vec<f64>>()
            })
            .collect()
    }
}
