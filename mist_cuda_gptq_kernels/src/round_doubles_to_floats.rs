use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::constants::F64_ALIGNMENT_BYTES;
use crate::cuda_gptq_kernels_error::CudaGptqKernelsError;
use crate::gptq_buffer_argument::GptqBufferArgument;
use crate::gptq_buffer_requirement::GptqBufferRequirement;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RoundDoublesToFloats {
    pub doubles: CudaDeviceRegion,
    pub element_count: NonZeroU32,
    pub floats: CudaDeviceRegion,
}

impl RoundDoublesToFloats {
    pub(crate) fn validate(&self) -> Result<(), CudaGptqKernelsError> {
        self.doubles
            .device_pointer
            .is_multiple_of(F64_ALIGNMENT_BYTES)
            .then_some(())
            .ok_or(
                CudaGptqKernelsError::RoundDoublesToFloatsDoublesNotF64Aligned {
                    device_pointer: self.doubles.device_pointer,
                },
            )
            .and_then(|()| {
                [
                    GptqBufferRequirement {
                        argument: GptqBufferArgument::RoundDoublesToFloatsDoubles,
                        allocation: self.doubles,
                        required_byte_count: checked_region_byte_count(
                            &[self.element_count.get()],
                            size_of::<f64>(),
                        ),
                    },
                    GptqBufferRequirement {
                        argument: GptqBufferArgument::RoundDoublesToFloatsFloats,
                        allocation: self.floats,
                        required_byte_count: checked_region_byte_count(
                            &[self.element_count.get()],
                            size_of::<f32>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(GptqBufferRequirement::ensure_satisfied)
            })
    }
}
