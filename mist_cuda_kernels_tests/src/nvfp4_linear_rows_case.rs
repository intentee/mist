use std::num::NonZeroU32;

use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::nvfp4_linear_rows::Nvfp4LinearRows;
use mist_cuda_kernels::nvfp4_weight::Nvfp4Weight;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_nvfp4_reference::nvfp4_rows::Nvfp4Rows;
use mist_synthetic_safetensors_shard::split_mix64::SplitMix64;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::linear_rows_case::LinearRowsCase;

#[derive(Clone, Debug)]
pub struct Nvfp4LinearRowsCase {
    pub input_rows: Vec<f32>,
    pub weight: Nvfp4Rows,
    pub row_count: NonZeroU32,
    pub input_column_count: NonZeroU32,
    pub output_column_count: NonZeroU32,
}

impl Nvfp4LinearRowsCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of dimensions that do not fit `usize`.
    pub fn seeded(
        row_count: NonZeroU32,
        input_column_count: NonZeroU32,
        output_column_count: NonZeroU32,
    ) -> Result<Self, CudaKernelsTestsError> {
        let [
            row_count_value,
            input_column_count_value,
            output_column_count_value,
        ] = [
            row_count.get(),
            input_column_count.get(),
            output_column_count.get(),
        ]
        .map(usize::try_from);
        let row_count_value =
            row_count_value.map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let input_column_count_value =
            input_column_count_value.map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let output_column_count_value =
            output_column_count_value.map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let mut generator = SplitMix64::new(17);

        Ok(Self {
            input_rows: (0..row_count_value.saturating_mul(input_column_count_value))
                .map(|_| generator.next_uniform_f32_between_minus_one_and_one())
                .collect(),
            weight: Nvfp4Rows::seeded(29, output_column_count_value, input_column_count_value, 3.7),
            row_count,
            input_column_count,
            output_column_count,
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of weights that cannot be decompressed, or of the BF16 projection that does not run.
    pub fn decompressed_weight_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        self.weight
            .decompressed_values()
            .ok_or(CudaKernelsTestsError::Nvfp4WeightNotDecompressed)
            .and_then(|weight| {
                LinearRowsCase {
                    input_rows: self.input_rows.clone(),
                    input_dtype: &Bf16Dtype,
                    weight,
                    weight_dtype: &F32Dtype,
                    row_count: self.row_count,
                    input_column_count: self.input_column_count,
                    output_column_count: self.output_column_count,
                }
                .kernel_output_bytes(case_device_memory, &F32Dtype, |logit_rows| {
                    kernels.f32_weight_logit_rows(logit_rows)
                })
            })
            .and_then(|logit_bytes| {
                F32Dtype
                    .decode_to_f32(&logit_bytes)
                    .and_then(|logits| Bf16Dtype.decode_to_f64(&Bf16Dtype.encode_from_f32(&logits)))
                    .ok_or(CudaKernelsTestsError::DownloadedByteCountNotDtypeMultiple)
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, of an output size that overflows, or of the NVFP4 projection that does not run.
    pub fn nvfp4_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        let input_rows =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.input_rows))?;
        let packed_rows = case_device_memory.uploaded(&self.weight.packed_rows)?;
        let block_scale_rows = case_device_memory.uploaded(&self.weight.block_scale_rows)?;
        let global_scale = case_device_memory.uploaded(&self.weight.global_scale.to_le_bytes())?;
        let output_byte_count = u64::from(self.row_count.get())
            .checked_mul(u64::from(self.output_column_count.get()))
            .and_then(|output_count| Bf16Dtype.checked_storage_bytes(output_count))
            .ok_or(CudaKernelsTestsError::OutputByteCountOverflow)?;
        let output_rows = case_device_memory.allocated(
            usize::try_from(output_byte_count)
                .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?,
        )?;

        kernels
            .nvfp4_linear_rows(Nvfp4LinearRows {
                input_rows: *input_rows,
                weight: Nvfp4Weight {
                    packed_rows: *packed_rows,
                    block_scale_rows: *block_scale_rows,
                    global_scale: *global_scale,
                },
                row_count: self.row_count,
                input_column_count: self.input_column_count,
                output_column_count: self.output_column_count,
                output_rows: *output_rows,
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        case_device_memory.downloaded(&output_rows, &Bf16Dtype)
    }
}
