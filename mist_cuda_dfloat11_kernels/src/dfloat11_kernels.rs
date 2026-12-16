use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_dfloat11::constants::DFLOAT11_BLOCK_THREADS;

use crate::decompress_dfloat11_bf16::DecompressDfloat11Bf16;
use crate::dfloat11_kernel::Dfloat11Kernel;
use crate::dfloat11_kernels_error::Dfloat11KernelsError;

#[derive(Debug)]
pub struct Dfloat11Kernels {
    kernels: LoadedCudaKernelFamily<Dfloat11Kernel>,
}

impl Dfloat11Kernels {
    /// # Errors
    ///
    /// Returns [`Dfloat11KernelsError::KernelsNotLoaded`] when the CUDA module cannot be loaded.
    pub fn load(device: &CudaDevice) -> Result<Self, Dfloat11KernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(Dfloat11KernelsError::KernelsNotLoaded)
    }

    /// Validates and enqueues bit-exact `DFloat11` BF16 matrix decompression on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`Dfloat11KernelsError`] when buffer validation or kernel launch fails.
    pub fn enqueue_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: DecompressDfloat11Bf16,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Dfloat11KernelsError> {
        arguments.validate().and_then(|()| {
            let block_count = arguments.block_count();
            let DecompressDfloat11Bf16 {
                codebook_words,
                sign_mantissa,
                exponent_bitstream,
                block_bit_offsets,
                thread_bit_offsets,
                element_count,
                output_bf16,
            } = arguments;

            let mut codebook_ptr = codebook_words.device_pointer;
            let mut sign_mantissa_ptr = sign_mantissa.device_pointer;
            let mut bitstream_ptr = exponent_bitstream.device_pointer;
            let mut block_offsets_ptr = block_bit_offsets.device_pointer;
            let mut thread_offsets_ptr = thread_bit_offsets.device_pointer;
            let mut element_count_arg = element_count.get();
            let mut output_ptr = output_bf16.device_pointer;
            let mut dependent_launch_flag = dependent_launch.kernel_parameter();

            self.kernels
                .launch_on_optional_stream(
                    device,
                    Some(stream),
                    PlannedKernelLaunch {
                        kernel: Dfloat11Kernel::DecompressBf16,
                        shape: GridAndBlockDimensions {
                            block_count_x: block_count,
                            block_count_y: 1,
                            threads_per_block: DFLOAT11_BLOCK_THREADS,
                        },
                    },
                    &mut [
                        (&raw mut codebook_ptr).cast(),
                        (&raw mut sign_mantissa_ptr).cast(),
                        (&raw mut bitstream_ptr).cast(),
                        (&raw mut block_offsets_ptr).cast(),
                        (&raw mut thread_offsets_ptr).cast(),
                        (&raw mut element_count_arg).cast(),
                        (&raw mut output_ptr).cast(),
                        (&raw mut dependent_launch_flag).cast(),
                    ],
                )
                .map_err(Dfloat11KernelsError::KernelNotRun)
        })
    }

    /// # Errors
    ///
    /// Returns [`Dfloat11KernelsError::KernelsNotUnloaded`] when CUDA module unloading fails.
    pub fn unload(self, device: &CudaDevice) -> Result<(), Dfloat11KernelsError> {
        self.kernels
            .unload(device)
            .map_err(Dfloat11KernelsError::KernelsNotUnloaded)
    }
}
