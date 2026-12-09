use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_projection_tile_shapes::constants::MMA_CHAIN_SEGMENT_COUNT;
use mist_dtype::dtype::Dtype;
use mist_f64_transformer::dense_matrix::DenseMatrix;
use mist_mma_reference::bf16_mma_dot_product::bf16_mma_dot_product;

use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;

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
    /// Returns the [`KernelFamiliesTestsError`] of a generated value that does not fit `u16`.
    pub fn seeded(
        input_dtype: &'static dyn Dtype,
        weight_dtype: &'static dyn Dtype,
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        output_column_count: NonZeroU32,
    ) -> Result<Self, KernelFamiliesTestsError> {
        let values_of =
            |count: NonZeroU32, multiplier: u32, modulus: NonZeroU32, scale: f32, offset: f32| {
                (0..count.get().saturating_mul(input_column_count.get()))
                    .map(|index| {
                        u16::try_from(index.wrapping_mul(multiplier) % modulus)
                            .map(|value| f32::from(value) / scale - offset)
                            .map_err(KernelFamiliesTestsError::CaseElementResidueExceedsU16)
                    })
                    .collect::<Result<Vec<f32>, KernelFamiliesTestsError>>()
            };

        Ok(Self {
            input_rows: values_of(
                row_count,
                7919,
                NonZeroU32::MIN.saturating_add(2000),
                1000.0,
                1.0,
            )?,
            input_dtype,
            weight: values_of(
                output_column_count,
                104_729,
                NonZeroU32::MIN.saturating_add(2002),
                2000.0,
                0.5,
            )?,
            weight_dtype,
            row_count,
            input_column_count,
            output_column_count,
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a generated value that does not fit `u16`.
    pub fn spanning_row_tiles(
        input_dtype: &'static dyn Dtype,
        weight_dtype: &'static dyn Dtype,
    ) -> Result<Self, KernelFamiliesTestsError> {
        Self::seeded(
            input_dtype,
            weight_dtype,
            NonZeroU32::MIN.saturating_add(19),
            NonZeroU32::MIN.saturating_add(1511),
            NonZeroU32::MIN.saturating_add(1099),
        )
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of an input width that does not fit `usize`.
    pub fn each_row_alone(&self) -> Result<Vec<Self>, KernelFamiliesTestsError> {
        usize::try_from(self.input_column_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
            .map(|input_column_count| {
                self.input_rows
                    .chunks(input_column_count)
                    .map(|input_row| Self {
                        input_rows: input_row.to_vec(),
                        row_count: NonZeroU32::MIN,
                        ..self.clone()
                    })
                    .collect()
            })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of an output size that overflows or does not fit `usize`, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_output_bytes(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        output_dtype: &dyn Dtype,
        launch: impl FnOnce(LinearRows) -> Result<(), KernelFamiliesTestsError>,
    ) -> Result<Vec<u8>, KernelFamiliesTestsError> {
        self.launched_output_rows(case_device_memory, output_dtype, launch)
            .and_then(|output_rows| case_device_memory.downloaded_bytes(&output_rows))
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of an output size that overflows or does not fit `usize`, of device memory that cannot be allocated, written or read, of a kernel that does not run, or of output bytes that are not whole values of the output dtype.
    pub fn kernel_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        output_dtype: &dyn Dtype,
        launch: impl FnOnce(LinearRows) -> Result<(), KernelFamiliesTestsError>,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.launched_output_rows(case_device_memory, output_dtype, launch)
            .and_then(|output_rows| case_device_memory.downloaded(&output_rows, output_dtype))
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of inputs or weights that do not round trip through BF16, or of an input width that does not fit `usize`.
    pub fn reference_output_rows(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.rounded_operands()
            .and_then(|[input_rows, weight]| self.output_rows_of(&input_rows, &weight))
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of inputs or weights that do not round trip through BF16, or of an input width that does not fit `usize`.
    pub fn sums_of_absolute_products(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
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

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of an input width that does not fit `usize` or of operands the tensor-core emulation rejects.
    pub fn tensor_core_dot_products(&self) -> Result<Vec<f32>, KernelFamiliesTestsError> {
        let input_bytes = self.input_dtype.encode_from_f32(&self.input_rows);
        let weight_bytes = self.weight_dtype.encode_from_f32(&self.weight);
        let segment_count = NonZeroUsize::try_from(MMA_CHAIN_SEGMENT_COUNT)
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;

        usize::try_from(self.input_column_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
            .and_then(|input_column_count| {
                let row_byte_count = input_column_count.saturating_mul(size_of::<u16>());

                input_bytes
                    .chunks(row_byte_count)
                    .flat_map(|input_row| {
                        weight_bytes.chunks(row_byte_count).map(move |weight_row| {
                            bf16_mma_dot_product(input_row, weight_row, segment_count)
                                .map_err(KernelFamiliesTestsError::TensorCoreEmulationRejected)
                        })
                    })
                    .collect()
            })
    }

    fn launched_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        output_dtype: &dyn Dtype,
        launch: impl FnOnce(LinearRows) -> Result<(), KernelFamiliesTestsError>,
    ) -> Result<CudaDeviceAllocation, KernelFamiliesTestsError> {
        let input_rows =
            case_device_memory.uploaded(&self.input_dtype.encode_from_f32(&self.input_rows))?;
        let weight =
            case_device_memory.uploaded(&self.weight_dtype.encode_from_f32(&self.weight))?;
        let output_byte_count = u64::from(self.row_count.get())
            .checked_mul(u64::from(self.output_column_count.get()))
            .and_then(|output_count| output_dtype.checked_storage_bytes(output_count))
            .ok_or(KernelFamiliesTestsError::OutputByteCountOverflow)?;
        let output_rows = case_device_memory.allocated(
            usize::try_from(output_byte_count)
                .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?,
        )?;

        launch(LinearRows {
            input_rows: *input_rows,
            weight: *weight,
            row_count: self.row_count,
            input_column_count: self.input_column_count,
            output_column_count: self.output_column_count,
            output_rows: *output_rows,
        })?;

        Ok(output_rows)
    }

    fn output_rows_of(
        &self,
        input_rows: &[f64],
        weight: &[f64],
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        usize::try_from(self.input_column_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
            .map(|input_column_count| {
                let matrix = DenseMatrix::from_row_major(weight, input_column_count);

                input_rows
                    .chunks(input_column_count)
                    .flat_map(|row| matrix.multiply_vector(row))
                    .collect()
            })
    }

    fn rounded_operands(&self) -> Result<[Vec<f64>; 2], KernelFamiliesTestsError> {
        self.input_dtype
            .decode_to_f64(&self.input_dtype.encode_from_f32(&self.input_rows))
            .and_then(|input_rows| {
                self.weight_dtype
                    .decode_to_f64(&self.weight_dtype.encode_from_f32(&self.weight))
                    .map(|weight| [input_rows, weight])
            })
            .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)
    }
}
