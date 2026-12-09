use std::fmt::Debug;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;

#[derive(Clone, Copy, Debug)]
pub struct BufferArgumentRequiredBytes<TArgument> {
    pub argument: TArgument,
    pub allocation: CudaDeviceRegion,
    pub required_byte_count: Option<usize>,
}

impl<TArgument: Debug> BufferArgumentRequiredBytes<TArgument> {
    /// # Errors
    ///
    /// Returns the [`KernelBufferArgumentCheckError`] of a required byte count that overflowed, or of an allocation smaller than it.
    pub fn ensure_satisfied(self) -> Result<(), KernelBufferArgumentCheckError<TArgument>> {
        let Self {
            argument,
            allocation:
                CudaDeviceRegion {
                    byte_count: allocation_byte_count,
                    ..
                },
            required_byte_count,
        } = self;

        match required_byte_count {
            None => Err(KernelBufferArgumentCheckError::RequiredByteCountOverflow { argument }),
            Some(required_byte_count) if required_byte_count > allocation_byte_count => {
                Err(KernelBufferArgumentCheckError::BufferTooSmall {
                    argument,
                    required_byte_count,
                    allocation_byte_count,
                })
            }
            Some(_) => Ok(()),
        }
    }
}
