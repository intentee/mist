use std::num::NonZeroU32;

use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::nvfp4_token_rows::Nvfp4TokenRows;
use mist_cuda_kernels::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_nvfp4_token_quantization::nvfp4_input_scales::Nvfp4InputScales;
use mist_nvfp4_token_quantization::nvfp4_token_row::Nvfp4TokenRow;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::host_nvfp4_token_rows::HostNvfp4TokenRows;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;

#[derive(Clone, Debug)]
pub struct Nvfp4TokenRowsCase {
    pub input_rows: Vec<f32>,
    pub row_count: NonZeroU32,
    pub column_count: NonZeroU32,
    pub input_scales: Nvfp4InputScales,
}

impl Nvfp4TokenRowsCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, of sizes that overflow, or of a kernel that does not run.
    pub fn downloaded_kernel_quantized_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<HostNvfp4TokenRows, CudaKernelsTestsError> {
        let Nvfp4InputScales {
            global_scale,
            reciprocal_global_scale,
        } = self.input_scales;
        let input_rows =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.input_rows))?;
        let input_scales = case_device_memory
            .uploaded(&F32Dtype.encode_from_f32(&[global_scale, reciprocal_global_scale]))?;
        let element_count = usize::try_from(self.row_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?
            .checked_mul(
                usize::try_from(self.column_count.get())
                    .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?,
            )
            .ok_or(CudaKernelsTestsError::OutputByteCountOverflow)?;
        let packed_code_rows = case_device_memory.allocated(element_count / 2)?;
        let block_scale_rows = case_device_memory.allocated(element_count / 16)?;

        kernels
            .quantize_nvfp4_token_rows(QuantizeNvfp4TokenRows {
                input_rows: *input_rows,
                row_count: self.row_count,
                column_count: self.column_count,
                input_scales: *input_scales,
                quantized_rows: Nvfp4TokenRows {
                    packed_code_rows: *packed_code_rows,
                    block_scale_rows: *block_scale_rows,
                },
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        Ok(HostNvfp4TokenRows {
            packed_code_rows: case_device_memory.downloaded_bytes(&packed_code_rows)?,
            block_scale_rows: case_device_memory.downloaded_bytes(&block_scale_rows)?,
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of inputs that do not round trip through BF16, of a row width that does not fit `usize`, or of rows the emulation rejects.
    pub fn emulated_quantized_rows(&self) -> Result<HostNvfp4TokenRows, CudaKernelsTestsError> {
        let input_rows = Bf16Dtype
            .decode_to_f32(&Bf16Dtype.encode_from_f32(&self.input_rows))
            .ok_or(CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple)?;
        let column_count = usize::try_from(self.column_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;

        input_rows
            .chunks(column_count)
            .map(|row| Nvfp4TokenRow::quantized(row, self.input_scales))
            .collect::<Result<Vec<Nvfp4TokenRow>, _>>()
            .map_err(CudaKernelsTestsError::Nvfp4TokenQuantizationRejected)
            .map(|rows| HostNvfp4TokenRows {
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
}
