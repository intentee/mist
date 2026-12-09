use std::num::NonZeroU32;

use mist_cuda_activation_quantization_kernels::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_activation_quantization::nvfp4_token_row::Nvfp4TokenRow;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::host_nvfp4_quantized_rows::HostNvfp4QuantizedRows;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::nvfp4_quantized_row_allocations::Nvfp4QuantizedRowAllocations;

#[derive(Clone, Debug)]
pub struct Nvfp4TokenRowsCase {
    pub input_rows: Vec<f32>,
    pub row_count: NonZeroU32,
    pub row_bytes: Nvfp4RowBytes,
    pub input_global_scale: Nvfp4InputGlobalScale,
}

impl Nvfp4TokenRowsCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of sizes that overflow, or of a kernel that does not run.
    pub fn downloaded_kernel_quantized_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<HostNvfp4QuantizedRows, KernelFamiliesTestsError> {
        self.kernel_quantized_rows(case_device_memory, kernels)
            .and_then(
                |Nvfp4QuantizedRowAllocations {
                     packed_code_rows,
                     block_scale_rows,
                 }| {
                    Ok(HostNvfp4QuantizedRows {
                        packed_code_rows: case_device_memory.downloaded_bytes(&packed_code_rows)?,
                        block_scale_rows: case_device_memory.downloaded_bytes(&block_scale_rows)?,
                    })
                },
            )
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of inputs that do not round trip through BF16, of a row width that does not fit `usize`, or of rows the emulation rejects.
    pub fn emulated_quantized_rows(
        &self,
    ) -> Result<HostNvfp4QuantizedRows, KernelFamiliesTestsError> {
        let input_rows = Bf16Dtype
            .decode_to_f32(&Bf16Dtype.encode_from_f32(&self.input_rows))
            .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)?;
        let column_count = usize::try_from(self.row_bytes.columns().get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;

        input_rows
            .chunks(column_count)
            .map(|row| Nvfp4TokenRow::quantized(row, self.input_global_scale))
            .collect::<Result<Vec<Nvfp4TokenRow>, _>>()
            .map_err(KernelFamiliesTestsError::Nvfp4TokenQuantizationRejected)
            .map(|rows| HostNvfp4QuantizedRows {
                packed_code_rows: rows
                    .iter()
                    .flat_map(|Nvfp4TokenRow { packed_codes, .. }| packed_codes.clone())
                    .collect(),
                block_scale_rows: rows
                    .iter()
                    .flat_map(
                        |Nvfp4TokenRow {
                             block_scale_codes, ..
                         }| block_scale_codes.clone(),
                    )
                    .collect(),
            })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of columns that are not whole NVFP4 blocks, of device memory that cannot be allocated or written, of sizes that overflow, or of a kernel that does not run.
    pub fn kernel_quantized_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Nvfp4QuantizedRowAllocations, KernelFamiliesTestsError> {
        let Nvfp4InputGlobalScale {
            global_scale,
            reciprocal_global_scale,
        } = self.input_global_scale;
        let packed_byte_count = self.row_bytes.packed_byte_count();
        let block_scale_byte_count = self.row_bytes.block_scale_byte_count();
        let row_count = usize::try_from(self.row_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let allocated_rows = |row_byte_count: NonZeroU32| {
            usize::try_from(row_byte_count.get())
                .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
                .and_then(|row_byte_count| {
                    row_count
                        .checked_mul(row_byte_count)
                        .ok_or(KernelFamiliesTestsError::OutputByteCountOverflow)
                })
                .and_then(|byte_count| case_device_memory.allocated(byte_count))
        };
        let input_rows =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.input_rows))?;
        let input_global_scale = case_device_memory
            .uploaded(&F32Dtype.encode_from_f32(&[global_scale, reciprocal_global_scale]))?;
        let quantized_rows = Nvfp4QuantizedRowAllocations {
            packed_code_rows: allocated_rows(packed_byte_count)?,
            block_scale_rows: allocated_rows(block_scale_byte_count)?,
        };

        kernels
            .activation_quantization()
            .quantize_nvfp4_token_rows(
                kernels.device(),
                QuantizeNvfp4TokenRows {
                    input_rows: *input_rows,
                    token_count: self.row_count,
                    row_bytes: self.row_bytes,
                    input_global_scale: *input_global_scale,
                    quantized_rows: quantized_rows.regions(),
                },
            )
            .map_err(KernelFamiliesTestsError::ActivationQuantizationKernelNotRun)
            .map(|()| quantized_rows)
    }
}
