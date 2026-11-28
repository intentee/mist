use std::num::NonZeroU32;

use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use mist_cuda_kernels::fp8_e4m3_token_rows::Fp8E4m3TokenRows;
use mist_cuda_kernels::fp8_e4m3_weight::Fp8E4m3Weight;
use mist_cuda_kernels::quantize_fp8_e4m3_token_rows::QuantizeFp8E4m3TokenRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_fp8_e4m3_token_quantization::fp8_e4m3_token_row::Fp8E4m3TokenRow;
use mist_reference_transformer::dense_matrix::DenseMatrix;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::device_fp8_e4m3_token_rows::DeviceFp8E4m3TokenRows;
use crate::fp8_e4m3_quantized_rows::Fp8E4m3QuantizedRows;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;

#[derive(Clone, Debug)]
pub struct Fp8E4m3LinearRowsCase {
    pub input_rows: Vec<f32>,
    pub weight_codes: Vec<u8>,
    pub output_channel_scales: Vec<f32>,
    pub row_count: NonZeroU32,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
}

impl Fp8E4m3LinearRowsCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of a generated value that does not fit `u16` or a weight code that does not fit `u8`.
    pub fn seeded(
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        output_column_count: NonZeroU32,
    ) -> Result<Self, CudaKernelsTestsError> {
        let input_rows = (0..row_count.get().saturating_mul(input_column_count.get()))
            .map(|index| {
                u16::try_from(index.wrapping_mul(7919) % 2001)
                    .map(|value| f32::from(value) / 250.0 - 4.0)
                    .map_err(CudaKernelsTestsError::CaseElementResidueExceedsU16)
            })
            .collect::<Result<Vec<f32>, CudaKernelsTestsError>>()?;
        let weight_codes = (0..output_column_count
            .get()
            .saturating_mul(input_column_count.get()))
            .map(|index| {
                u8::try_from(index.wrapping_mul(104_729) % 251)
                    .map(|code| if code == 0x7f { 0x7e } else { code })
                    .map_err(CudaKernelsTestsError::WeightCodeExceedsU8)
            })
            .collect::<Result<Vec<u8>, CudaKernelsTestsError>>()?;
        let output_channel_scales = (0..output_column_count.get())
            .map(|column| {
                u16::try_from(column.wrapping_mul(31) % 97)
                    .map(|value| (f32::from(value) + 1.0) / 4096.0)
                    .map_err(CudaKernelsTestsError::CaseElementResidueExceedsU16)
            })
            .collect::<Result<Vec<f32>, CudaKernelsTestsError>>()?;

        Ok(Self {
            input_rows,
            weight_codes,
            output_channel_scales,
            row_count,
            input_column_count,
            output_column_count,
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of inputs that do not round trip through BF16 or of an input width that does not fit `usize`.
    pub fn host_quantized_rows(&self) -> Result<Fp8E4m3QuantizedRows, CudaKernelsTestsError> {
        self.bf16_input_rows().and_then(|input_rows| {
            self.input_width().map(|input_column_count| {
                let rows = input_rows
                    .chunks(input_column_count)
                    .map(Fp8E4m3TokenRow::quantized)
                    .collect::<Vec<Fp8E4m3TokenRow>>();

                Fp8E4m3QuantizedRows {
                    codes: rows
                        .iter()
                        .flat_map(|Fp8E4m3TokenRow { codes, .. }| codes.clone())
                        .collect(),
                    token_scales: rows
                        .iter()
                        .map(|&Fp8E4m3TokenRow { scale, .. }| scale)
                        .collect(),
                }
            })
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, of sizes that overflow, or of a kernel that does not run.
    pub fn kernel_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        let quantized = self.quantized_on_device(case_device_memory, kernels)?;
        let weight_code_rows = case_device_memory.uploaded(&self.weight_codes)?;
        let output_channel_scales =
            case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.output_channel_scales))?;
        let output_rows = case_device_memory
            .allocated(self.element_byte_count(self.output_column_count, size_of::<u16>())?)?;

        kernels
            .fp8_e4m3_linear_rows(Fp8E4m3LinearRows {
                input_rows: Fp8E4m3TokenRows {
                    code_rows: *quantized.code_rows,
                    token_scales: *quantized.token_scales,
                },
                weight: Fp8E4m3Weight {
                    code_rows: *weight_code_rows,
                    output_channel_scales: *output_channel_scales,
                },
                row_count: self.row_count,
                input_column_count: self.input_column_count,
                output_column_count: self.output_column_count,
                output_rows: *output_rows,
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        case_device_memory.downloaded(&output_rows, &Bf16Dtype)
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, of sizes that overflow, or of a kernel that does not run.
    pub fn kernel_quantized_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<Fp8E4m3QuantizedRows, CudaKernelsTestsError> {
        self.quantized_on_device(case_device_memory, kernels)
            .and_then(|quantized| {
                case_device_memory
                    .downloaded_bytes(&quantized.code_rows)
                    .and_then(|codes| {
                        case_device_memory
                            .downloaded_bytes(&quantized.token_scales)
                            .and_then(|scale_bytes| {
                                let (scale_words, remainder) = scale_bytes.as_chunks::<4>();

                                remainder
                                    .is_empty()
                                    .then(|| Fp8E4m3QuantizedRows {
                                        codes,
                                        token_scales: scale_words
                                            .iter()
                                            .map(|&word| f32::from_le_bytes(word))
                                            .collect(),
                                    })
                                    .ok_or(
                                        CudaKernelsTestsError::DownloadedByteCountNotDtypeMultiple,
                                    )
                            })
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of inputs that do not round trip through BF16, of codes that do not decode, or of an input width that does not fit `usize`.
    pub fn reference_output_rows(&self) -> Result<Vec<f64>, CudaKernelsTestsError> {
        self.dequantized_operands()
            .and_then(|[input_rows, weight]| self.output_rows_of(&input_rows, &weight))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of inputs that do not round trip through BF16, of codes that do not decode, or of an input width that does not fit `usize`.
    pub fn sums_of_absolute_products(&self) -> Result<Vec<f64>, CudaKernelsTestsError> {
        self.dequantized_operands()
            .and_then(|[input_rows, weight]| {
                self.output_rows_of(
                    &input_rows
                        .iter()
                        .map(|value| value.abs())
                        .collect::<Vec<f64>>(),
                    &weight.iter().map(|value| value.abs()).collect::<Vec<f64>>(),
                )
            })
    }

    fn bf16_input_rows(&self) -> Result<Vec<f32>, CudaKernelsTestsError> {
        Bf16Dtype
            .decode_to_f32(&Bf16Dtype.encode_from_f32(&self.input_rows))
            .ok_or(CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple)
    }

    fn dequantized_operands(&self) -> Result<[Vec<f64>; 2], CudaKernelsTestsError> {
        let Fp8E4m3QuantizedRows {
            codes,
            token_scales,
        } = self.host_quantized_rows()?;
        let input_column_count = self.input_width()?;

        F8E4m3Dtype
            .decode_to_f64(&codes)
            .zip(F8E4m3Dtype.decode_to_f64(&self.weight_codes))
            .ok_or(CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple)
            .map(|(input_values, weight_values)| {
                [
                    input_values
                        .chunks(input_column_count)
                        .zip(&token_scales)
                        .flat_map(|(row, &scale)| {
                            row.iter().map(move |&value| value * f64::from(scale))
                        })
                        .collect(),
                    weight_values
                        .chunks(input_column_count)
                        .zip(&self.output_channel_scales)
                        .flat_map(|(row, &scale)| {
                            row.iter().map(move |&value| value * f64::from(scale))
                        })
                        .collect(),
                ]
            })
    }

    fn element_byte_count(
        &self,
        column_count: NonZeroU32,
        element_byte_count: usize,
    ) -> Result<usize, CudaKernelsTestsError> {
        u64::from(self.row_count.get())
            .checked_mul(u64::from(column_count.get()))
            .ok_or(CudaKernelsTestsError::OutputByteCountOverflow)
            .and_then(|element_count| {
                usize::try_from(element_count).map_err(CudaKernelsTestsError::DimensionExceedsUsize)
            })
            .and_then(|element_count| {
                element_count
                    .checked_mul(element_byte_count)
                    .ok_or(CudaKernelsTestsError::OutputByteCountOverflow)
            })
    }

    fn input_width(&self) -> Result<usize, CudaKernelsTestsError> {
        usize::try_from(self.input_column_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)
    }

    fn output_rows_of(
        &self,
        input_rows: &[f64],
        weight: &[f64],
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        self.input_width().map(|input_column_count| {
            let matrix = DenseMatrix::from_row_major(weight, input_column_count);

            input_rows
                .chunks(input_column_count)
                .flat_map(|row| matrix.multiply_vector(row))
                .collect()
        })
    }

    fn quantized_on_device(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<DeviceFp8E4m3TokenRows, CudaKernelsTestsError> {
        let input_rows =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.input_rows))?;
        let code_rows = case_device_memory
            .allocated(self.element_byte_count(self.input_column_count, size_of::<u8>())?)?;
        let token_scales = case_device_memory.allocated(
            usize::try_from(self.row_count.get())
                .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?
                .checked_mul(size_of::<f32>())
                .ok_or(CudaKernelsTestsError::OutputByteCountOverflow)?,
        )?;

        kernels
            .quantize_fp8_e4m3_token_rows(QuantizeFp8E4m3TokenRows {
                input_rows: *input_rows,
                row_count: self.row_count,
                column_count: self.input_column_count,
                quantized_rows: Fp8E4m3TokenRows {
                    code_rows: *code_rows,
                    token_scales: *token_scales,
                },
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)
            .map(|()| DeviceFp8E4m3TokenRows {
                code_rows,
                token_scales,
            })
    }
}
