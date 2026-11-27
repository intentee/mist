use std::num::NonZeroU32;

use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::linear_rows::LinearRows;
use mist_dtype::dtype::Dtype;
use mist_reference_transformer::dense_matrix::DenseMatrix;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;

#[derive(Clone, Debug)]
pub struct LinearRowsCase {
    pub input_rows: Vec<f32>,
    pub input_dtype: &'static dyn Dtype,
    pub weight: Vec<f32>,
    pub weight_dtype: &'static dyn Dtype,
    pub row_count: NonZeroU32,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
}

impl LinearRowsCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of an output size that overflows or does not fit `usize`, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        output_dtype: &dyn Dtype,
        launch: impl FnOnce(LinearRows) -> Result<(), CudaKernelsError>,
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        let input_rows =
            case_device_memory.uploaded(&self.input_dtype.encode_from_f32(&self.input_rows))?;
        let weight =
            case_device_memory.uploaded(&self.weight_dtype.encode_from_f32(&self.weight))?;
        let output_byte_count = u64::from(self.row_count.get())
            .checked_mul(u64::from(self.output_column_count.get()))
            .and_then(|output_count| output_dtype.checked_storage_bytes(output_count))
            .ok_or(CudaKernelsTestsError::OutputByteCountOverflow)?;
        let output_rows = case_device_memory.allocated(
            usize::try_from(output_byte_count)
                .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?,
        )?;

        launch(LinearRows {
            input_rows: *input_rows,
            weight: *weight,
            row_count: self.row_count,
            input_column_count: self.input_column_count,
            output_column_count: self.output_column_count,
            output_rows: *output_rows,
        })
        .map_err(CudaKernelsTestsError::KernelNotRun)?;

        case_device_memory.downloaded(&output_rows, output_dtype)
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of inputs or weights that do not round trip through BF16, or of an input width that does not fit `usize`.
    pub fn reference_output_rows(&self) -> Result<Vec<f64>, CudaKernelsTestsError> {
        self.rounded_operands()
            .and_then(|[input_rows, weight]| self.output_rows_of(&input_rows, &weight))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of inputs or weights that do not round trip through BF16, or of an input width that does not fit `usize`.
    pub fn sums_of_absolute_products(&self) -> Result<Vec<f64>, CudaKernelsTestsError> {
        self.rounded_operands().and_then(|[input_rows, weight]| {
            self.output_rows_of(
                &input_rows
                    .iter()
                    .map(|value| value.abs())
                    .collect::<Vec<f64>>(),
                &weight.iter().map(|value| value.abs()).collect::<Vec<f64>>(),
            )
        })
    }

    fn output_rows_of(
        &self,
        input_rows: &[f64],
        weight: &[f64],
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        usize::try_from(self.input_column_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)
            .map(|input_column_count| {
                let matrix = DenseMatrix::from_row_major(weight, input_column_count);

                input_rows
                    .chunks(input_column_count)
                    .flat_map(|row| matrix.multiply_vector(row))
                    .collect()
            })
    }

    fn rounded_operands(&self) -> Result<[Vec<f64>; 2], CudaKernelsTestsError> {
        self.input_dtype
            .decode_to_f64(&self.input_dtype.encode_from_f32(&self.input_rows))
            .and_then(|input_rows| {
                self.weight_dtype
                    .decode_to_f64(&self.weight_dtype.encode_from_f32(&self.weight))
                    .map(|weight| [input_rows, weight])
            })
            .ok_or(CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple)
    }
}
