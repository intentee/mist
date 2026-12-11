use std::ffi::c_int;
use std::ffi::c_uint;
use std::ffi::c_void;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_function::CudaFunction;
use mist_cuda_driver_api::cuda_kernel_execution_configuration::CudaKernelExecutionConfiguration;
use mist_cuda_driver_api::cuda_module::CudaModule;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::constants::DYNAMIC_SHARED_MEMORY_BYTES_SYMBOL;
use crate::cuda_kernel_family::CudaKernelFamily;
use crate::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use crate::embedded_kernel_cubin::EmbeddedKernelCubin;
use crate::grid_and_block_dimensions::GridAndBlockDimensions;
use crate::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;

#[derive(Debug)]
pub struct LoadedCudaKernel<TKernel> {
    kernel: TKernel,
    module: CudaModule,
    function: CudaFunction,
    dynamic_shared_memory_bytes: c_uint,
}

impl<TKernel: CudaKernelFamily> LoadedCudaKernel<TKernel> {
    pub(crate) fn load(
        device: &CudaDevice,
        kernel: TKernel,
    ) -> Result<Self, LoadedCudaKernelFamilyError<TKernel>> {
        let EmbeddedKernelCubin {
            cubin,
            function_name,
            dynamic_shared_memory,
        } = kernel.image();
        let module = CudaModule::loaded(cubin)
            .map_err(|source| LoadedCudaKernelFamilyError::ModuleNotLoaded { kernel, source })?;
        let function = module
            .function(function_name)
            .map_err(|source| LoadedCudaKernelFamilyError::FunctionNotFound { kernel, source })?;
        let dynamic_shared_memory_bytes = match dynamic_shared_memory {
            DynamicSharedMemorySizing::Unused => 0,
            DynamicSharedMemorySizing::ReadFromModuleSymbol => {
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
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        GridAndBlockDimensions {
            block_count_x,
            block_count_y,
            threads_per_block,
        }: GridAndBlockDimensions,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), LoadedCudaKernelFamilyError<TKernel>> {
        let &Self {
            kernel,
            function,
            dynamic_shared_memory_bytes,
            ..
        } = self;
        let configuration = CudaKernelExecutionConfiguration {
            block_count_x,
            block_count_y,
            threads_per_block,
            dynamic_shared_memory_bytes,
        };
        let launch_result = match stream {
            Some(explicit_stream) => function.launch_as_programmatic_dependent_on_stream(
                device,
                explicit_stream,
                configuration,
                kernel_parameters,
            ),
            None => function.launch_as_programmatic_dependent(configuration, kernel_parameters),
        };

        launch_result
            .map_err(|source| LoadedCudaKernelFamilyError::KernelNotLaunched { kernel, source })
    }

    pub(crate) fn unload(self) -> Result<(), LoadedCudaKernelFamilyError<TKernel>> {
        let Self { kernel, module, .. } = self;

        module
            .unload()
            .map_err(|source| LoadedCudaKernelFamilyError::ModuleNotUnloaded { kernel, source })
    }

    fn module_dynamic_shared_memory_bytes(
        device: &CudaDevice,
        kernel: TKernel,
        module: &CudaModule,
    ) -> Result<c_uint, LoadedCudaKernelFamilyError<TKernel>> {
        let mut size_bytes = [0_u8; size_of::<c_uint>()];
        module
            .global(DYNAMIC_SHARED_MEMORY_BYTES_SYMBOL)
            .map_err(
                |source| LoadedCudaKernelFamilyError::DynamicSharedMemoryBytesSymbolNotFound {
                    kernel,
                    source,
                },
            )
            .and_then(|symbol| {
                (symbol.byte_count == size_bytes.len())
                    .then_some(symbol)
                    .ok_or(
                LoadedCudaKernelFamilyError::DynamicSharedMemoryBytesSymbolStorageSizeMismatch {
                    kernel,
                    symbol_storage_byte_count: symbol.byte_count,
                    expected_symbol_storage_byte_count: size_bytes.len(),
                },
                    )
            })
            .and_then(|symbol| {
                device
                    .copy_from_device(&symbol, 0, &mut size_bytes)
                    .map_err(LoadedCudaKernelFamilyError::DynamicSharedMemoryBytesNotRead)
            })
            .map(|()| c_uint::from_ne_bytes(size_bytes))
    }

    fn raised_dynamic_shared_memory_limit(
        kernel: TKernel,
        function: CudaFunction,
        bytes: c_uint,
    ) -> Result<c_uint, LoadedCudaKernelFamilyError<TKernel>> {
        let attribute_value = c_int::try_from(bytes).ok().ok_or(
            LoadedCudaKernelFamilyError::DynamicSharedMemoryBytesNotRepresentableAsAttributeValue {
                kernel,
                bytes,
            },
        )?;

        function
            .set_max_dynamic_shared_memory_bytes(attribute_value)
            .map(|()| bytes)
            .map_err(
                |source| LoadedCudaKernelFamilyError::DynamicSharedMemoryLimitNotRaised {
                    kernel,
                    bytes,
                    source,
                },
            )
    }
}
