use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_paged_attention_kernels::paged_attention_kernels_error::PagedAttentionKernelsError;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Debug, PartialEq)]
pub struct ElementPairCase {
    pub first: Vec<f32>,
    pub second: Vec<f32>,
}

impl ElementPairCase {
    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple`] when an operand does not encode to whole BF16 values.
    pub fn bf16_operands(&self) -> Result<[Vec<f64>; 2], KernelFamiliesTestsError> {
        Bf16Dtype
            .decode_to_f64(&Bf16Dtype.encode_from_f32(&self.first))
            .and_then(|first| {
                Bf16Dtype
                    .decode_to_f64(&Bf16Dtype.encode_from_f32(&self.second))
                    .map(|second| [first, second])
            })
            .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of an element count that is zero or does not fit `u32`, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_output_elements(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        launch: impl FnOnce(
            &CudaDeviceAllocation,
            &CudaDeviceAllocation,
            NonZeroU32,
            &CudaDeviceAllocation,
        ) -> Result<(), PagedAttentionKernelsError>,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let first_bytes = Bf16Dtype.encode_from_f32(&self.first);

        u32::try_from(self.first.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(KernelFamiliesTestsError::ElementCountNotNonZeroU32)
            .and_then(|element_count| {
                case_device_memory.uploaded(&first_bytes).and_then(|first| {
                    case_device_memory
                        .uploaded(&Bf16Dtype.encode_from_f32(&self.second))
                        .and_then(|second| {
                            case_device_memory
                                .allocated(first_bytes.len())
                                .and_then(|output| {
                                    launch(&first, &second, element_count, &output)
                                        .map_err(
                                            KernelFamiliesTestsError::PagedAttentionKernelNotRun,
                                        )
                                        .and_then(|()| {
                                            case_device_memory.downloaded(&output, &Bf16Dtype)
                                        })
                                })
                        })
                })
            })
    }
}
