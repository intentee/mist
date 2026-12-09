use std::ffi::c_int;
use std::ffi::c_uint;
use std::ffi::c_void;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_function::CudaFunction;
use mist_cuda_driver_api::cuda_kernel_execution_configuration::CudaKernelExecutionConfiguration;
use mist_cuda_driver_api::cuda_module::CudaModule;

use crate::constants::DYNAMIC_SHARED_MEMORY_BYTES_SYMBOL;
use crate::cuda_kernel_image::CudaKernelImage;
use crate::kernel_dynamic_shared_memory::KernelDynamicSharedMemory;
use crate::launch_shape::LaunchShape;
use crate::loadable_cuda_kernel::LoadableCudaKernel;
use crate::loaded_cuda_kernels_error::LoadedCudaKernelsError;

#[derive(Debug)]
pub struct LoadedCudaKernel<TKernel> {
    kernel: TKernel,
    module: CudaModule,
    function: CudaFunction,
    dynamic_shared_memory_bytes: c_uint,
}

impl<TKernel: LoadableCudaKernel> LoadedCudaKernel<TKernel> {
    pub(crate) fn load(
        device: &CudaDevice,
        kernel: TKernel,
    ) -> Result<Self, LoadedCudaKernelsError<TKernel>> {
        let CudaKernelImage {
            cubin,
            function_name,
            dynamic_shared_memory,
        } = kernel.image();
        let module = CudaModule::loaded(cubin)
            .map_err(|source| LoadedCudaKernelsError::ModuleNotLoaded { kernel, source })?;
        let function = module
            .function(function_name)
            .map_err(|source| LoadedCudaKernelsError::FunctionNotFound { kernel, source })?;
        let dynamic_shared_memory_bytes = match dynamic_shared_memory {
            KernelDynamicSharedMemory::Unused => 0,
            KernelDynamicSharedMemory::SizedByModuleSymbol => {
                Self::raised_dynamic_shared_memory_limit(
                    kernel,
                    function,
                    Self::module_dynamic_shared_memory_bytes(device, kernel, &module)?,
                )?
            }
        };

        Ok(Self {
            kernel,
            module,
            function,
            dynamic_shared_memory_bytes,
        })
    }

    pub(crate) fn launch(
        &self,
        LaunchShape {
            block_count_x,
            block_count_y,
            threads_per_block,
        }: LaunchShape,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), LoadedCudaKernelsError<TKernel>> {
        let &Self {
            kernel,
            function,
            dynamic_shared_memory_bytes,
            ..
        } = self;

        function
            .launch_as_programmatic_dependent(
                CudaKernelExecutionConfiguration {
                    block_count_x,
                    block_count_y,
                    threads_per_block,
                    dynamic_shared_memory_bytes,
                },
                kernel_parameters,
            )
            .map_err(|source| LoadedCudaKernelsError::KernelNotLaunched { kernel, source })
    }

    pub(crate) fn unload(self) -> Result<(), LoadedCudaKernelsError<TKernel>> {
        let Self { kernel, module, .. } = self;

        module
            .unload()
            .map_err(|source| LoadedCudaKernelsError::ModuleNotUnloaded { kernel, source })
    }

    fn module_dynamic_shared_memory_bytes(
        device: &CudaDevice,
        kernel: TKernel,
        module: &CudaModule,
    ) -> Result<c_uint, LoadedCudaKernelsError<TKernel>> {
        let mut size_bytes = [0_u8; size_of::<c_uint>()];
        let symbol = module
            .global(DYNAMIC_SHARED_MEMORY_BYTES_SYMBOL)
            .map_err(
                |source| LoadedCudaKernelsError::DynamicSharedMemoryBytesSymbolNotFound {
                    kernel,
                    source,
                },
            )?;

        (symbol.byte_count == size_bytes.len())
            .then_some(())
            .ok_or(
                LoadedCudaKernelsError::DynamicSharedMemoryBytesSymbolStorageSizeMismatch {
                    kernel,
                    symbol_storage_byte_count: symbol.byte_count,
                    expected_symbol_storage_byte_count: size_bytes.len(),
                },
            )?;
        device
            .copy_from_device(&symbol, 0, &mut size_bytes)
            .map_err(
                |source| LoadedCudaKernelsError::DynamicSharedMemoryBytesNotRead { kernel, source },
            )?;

        Ok(c_uint::from_ne_bytes(size_bytes))
    }

    fn raised_dynamic_shared_memory_limit(
        kernel: TKernel,
        function: CudaFunction,
        bytes: c_uint,
    ) -> Result<c_uint, LoadedCudaKernelsError<TKernel>> {
        let attribute_value = c_int::try_from(bytes).ok().ok_or(
            LoadedCudaKernelsError::DynamicSharedMemoryBytesNotRepresentableAsAttributeValue {
                kernel,
                bytes,
            },
        )?;

        function
            .set_max_dynamic_shared_memory_bytes(attribute_value)
            .map(|()| bytes)
            .map_err(
                |source| LoadedCudaKernelsError::DynamicSharedMemoryLimitNotRaised {
                    kernel,
                    bytes,
                    source,
                },
            )
    }
}
