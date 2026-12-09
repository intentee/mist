use std::num::NonZeroU32;
use std::num::NonZeroUsize;

use mist_cuda_activation_quantization_kernels::quantize_fp8_e4m3_token_rows::QuantizeFp8E4m3TokenRows;
use mist_cuda_dense_projection_kernels::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use mist_cuda_dense_projection_kernels::fp8_e4m3_weight::Fp8E4m3Weight;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_projection_tile_shapes::constants::MMA_CHAIN_SEGMENT_COUNT;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_fp8_e4m3_token_quantization::fp8_e4m3_token_row::Fp8E4m3TokenRow;
use mist_mma_reference::fp8_e4m3_mma_dot_product::fp8_e4m3_mma_dot_product;

use crate::device_fp8_e4m3_token_rows::DeviceFp8E4m3TokenRows;
use crate::host_fp8_e4m3_token_rows::HostFp8E4m3TokenRows;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;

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
    /// Returns the [`KernelFamiliesTestsError`] of a generated value that does not fit `u16` or a weight code that does not fit `u8`.
    pub fn seeded(
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        output_column_count: NonZeroU32,
    ) -> Result<Self, KernelFamiliesTestsError> {
        let input_rows = (0..row_count.get().saturating_mul(input_column_count.get()))
            .map(|index| {
                u16::try_from(index.wrapping_mul(7919) % 2001)
                    .map(|value| f32::from(value) / 250.0 - 4.0)
                    .map_err(KernelFamiliesTestsError::CaseElementResidueExceedsU16)
            })
            .collect::<Result<Vec<f32>, KernelFamiliesTestsError>>()?;
        let weight_codes = (0..output_column_count
            .get()
            .saturating_mul(input_column_count.get()))
            .map(|index| {
                u8::try_from(index.wrapping_mul(104_729) % 251)
                    .map(|code| if code == 0x7f { 0x7e } else { code })
                    .map_err(KernelFamiliesTestsError::WeightCodeExceedsU8)
            })
            .collect::<Result<Vec<u8>, KernelFamiliesTestsError>>()?;
        let output_channel_scales = (0..output_column_count.get())
            .map(|column| {
                u16::try_from(column.wrapping_mul(31) % 97)
                    .map(|value| (f32::from(value) + 1.0) / 4096.0)
                    .map_err(KernelFamiliesTestsError::CaseElementResidueExceedsU16)
            })
            .collect::<Result<Vec<f32>, KernelFamiliesTestsError>>()?;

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
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of sizes that overflow, or of a kernel that does not run.
    pub fn downloaded_kernel_quantized_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<HostFp8E4m3TokenRows, KernelFamiliesTestsError> {
        self.device_rows_quantized_by_kernel(case_device_memory, kernels)
            .and_then(
                |DeviceFp8E4m3TokenRows {
                     code_rows,
                     token_scales,
                 }| {
                    case_device_memory.downloaded_bytes(&code_rows).and_then(
                        |downloaded_code_rows| {
                            case_device_memory
                                .downloaded_u32s(&token_scales)
                                .map(|scale_bits| HostFp8E4m3TokenRows {
                                    code_rows: downloaded_code_rows,
                                    token_scales: scale_bits
                                        .into_iter()
                                        .map(f32::from_bits)
                                        .collect(),
                                })
                        },
                    )
                },
            )
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of inputs that do not round trip through BF16 or of an input width that does not fit `usize`.
    pub fn emulated_quantized_rows(
        &self,
    ) -> Result<HostFp8E4m3TokenRows, KernelFamiliesTestsError> {
        self.bf16_input_rows().and_then(|input_rows| {
            self.input_width().map(|input_column_count| {
                let rows = input_rows
                    .chunks(input_column_count)
                    .map(Fp8E4m3TokenRow::quantized)
                    .collect::<Vec<Fp8E4m3TokenRow>>();

                HostFp8E4m3TokenRows {
                    code_rows: rows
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
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of sizes that overflow, or of a kernel that does not run.
    pub fn kernel_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let quantized = self.device_rows_quantized_by_kernel(case_device_memory, kernels)?;
        let weight_code_rows = case_device_memory.uploaded(&self.weight_codes)?;
        let output_channel_scales =
            case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.output_channel_scales))?;
        let output_rows = case_device_memory
            .allocated(self.element_byte_count(self.output_column_count, size_of::<u16>())?)?;

        kernels
            .dense_projection()
            .fp8_e4m3_linear_rows(
                kernels.device(),
                Fp8E4m3LinearRows {
                    input_rows: Fp8E4m3ActivationRowsAndRowScales {
                        code_rows: *quantized.code_rows,
                        row_scales: *quantized.token_scales,
                    },
                    weight: Fp8E4m3Weight {
                        code_rows: *weight_code_rows,
                        output_channel_scales: *output_channel_scales,
                    },
                    row_count: self.row_count,
                    input_column_count: self.input_column_count,
                    output_column_count: self.output_column_count,
                    output_rows: *output_rows,
                },
            )
            .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)?;

        case_device_memory.downloaded(&output_rows, &Bf16Dtype)
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of inputs that do not round trip through BF16, of an input width that does not fit `usize`, or of operands the tensor-core emulation rejects.
    pub fn tensor_core_output_rows(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let HostFp8E4m3TokenRows {
            code_rows,
            token_scales,
        } = self.emulated_quantized_rows()?;
        let input_column_count = self.input_width()?;
        let segment_count = NonZeroUsize::try_from(MMA_CHAIN_SEGMENT_COUNT)
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;

        code_rows
            .chunks(input_column_count)
            .zip(&token_scales)
            .flat_map(|(input_codes, &token_scale)| {
                self.weight_codes
                    .chunks(input_column_count)
                    .zip(&self.output_channel_scales)
                    .map(move |(weight_codes, &output_channel_scale)| {
                        fp8_e4m3_mma_dot_product(input_codes, weight_codes, segment_count)
                            .map(|sum| token_scale * (output_channel_scale * sum))
                            .map_err(KernelFamiliesTestsError::TensorCoreEmulationRejected)
                    })
            })
            .collect::<Result<Vec<f32>, KernelFamiliesTestsError>>()
            .and_then(|output_rows| {
                Bf16Dtype
                    .decode_to_f64(&Bf16Dtype.encode_from_f32(&output_rows))
                    .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)
            })
    }

    pub(crate) fn device_rows_quantized_by_kernel(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<DeviceFp8E4m3TokenRows, KernelFamiliesTestsError> {
        let input_rows =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.input_rows))?;
        let code_rows = case_device_memory
            .allocated(self.element_byte_count(self.input_column_count, size_of::<u8>())?)?;
        let token_scales = case_device_memory.allocated(
            usize::try_from(self.row_count.get())
                .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
                .checked_mul(size_of::<f32>())
                .ok_or(KernelFamiliesTestsError::OutputByteCountOverflow)?,
        )?;

        kernels
            .activation_quantization()
            .quantize_fp8_e4m3_token_rows(
                kernels.device(),
                QuantizeFp8E4m3TokenRows {
                    input_rows: *input_rows,
                    token_count: self.row_count,
                    column_count: self.input_column_count,
                    quantized_rows: Fp8E4m3ActivationRowsAndRowScales {
                        code_rows: *code_rows,
                        row_scales: *token_scales,
                    },
                },
            )
            .map_err(KernelFamiliesTestsError::ActivationQuantizationKernelNotRun)
            .map(|()| DeviceFp8E4m3TokenRows {
                code_rows,
                token_scales,
            })
    }

    pub(crate) fn element_byte_count(
        &self,
        column_count: NonZeroU32,
        element_byte_count: usize,
    ) -> Result<usize, KernelFamiliesTestsError> {
        u64::from(self.row_count.get())
            .checked_mul(u64::from(column_count.get()))
            .ok_or(KernelFamiliesTestsError::OutputByteCountOverflow)
            .and_then(|element_count| {
                usize::try_from(element_count)
                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
            })
            .and_then(|element_count| {
                element_count
                    .checked_mul(element_byte_count)
                    .ok_or(KernelFamiliesTestsError::OutputByteCountOverflow)
            })
    }

    fn bf16_input_rows(&self) -> Result<Vec<f32>, KernelFamiliesTestsError> {
        Bf16Dtype
            .decode_to_f32(&Bf16Dtype.encode_from_f32(&self.input_rows))
            .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)
    }

    fn input_width(&self) -> Result<usize, KernelFamiliesTestsError> {
        usize::try_from(self.input_column_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
    }
}
