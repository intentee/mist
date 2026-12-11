use std::ffi::c_int;
use std::ffi::c_uint;
use std::ffi::c_void;
use std::ptr;

use crate::cu_launch_config::CuLaunchConfig;
use crate::cuda_device::CudaDevice;
use crate::cuda_driver_error::CudaDriverError;
use crate::cuda_kernel_execution_configuration::CudaKernelExecutionConfiguration;
use crate::cuda_status::CudaStatus;
use crate::cuda_stream::CudaStream;
use crate::programmatic_stream_serialization_attribute::ProgrammaticStreamSerializationAttribute;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuFuncSetAttribute"]
    fn cu_func_set_attribute(function: *mut c_void, attribute: c_int, value: c_int) -> c_uint;
    #[link_name = "cuLaunchKernelEx"]
    fn cu_launch_kernel_ex(
        config: *const CuLaunchConfig,
        function: *mut c_void,
        kernel_parameters: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> c_uint;
}

/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` = 8 in CUDA 13.2's `cuda.h`.
const MAX_DYNAMIC_SHARED_SIZE_BYTES_ATTRIBUTE: c_int = 8;

#[derive(Clone, Copy, Debug)]
pub struct CudaFunction {
    pub(crate) handle: *mut c_void,
}

unsafe impl Send for CudaFunction {}

unsafe impl Sync for CudaFunction {}

impl CudaFunction {
    /// Queues the function on the current context's default stream, letting it start before the kernel it follows completes.
    ///
    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a launch the driver rejects.
    pub fn launch_as_programmatic_dependent(
        self,
        execution_configuration: CudaKernelExecutionConfiguration,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), CudaDriverError> {
        self.launch_with_raw_stream(ptr::null_mut(), execution_configuration, kernel_parameters)
    }

    /// Queues the function on `stream` (making `device` current) with programmatic dependent launch enabled.
    ///
    /// `kernel_parameters` must point to live ABI-matching argument storage for the duration of the driver call.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or the driver rejects the launch.
    pub fn launch_as_programmatic_dependent_on_stream(
        self,
        device: &CudaDevice,
        stream: &CudaStream,
        execution_configuration: CudaKernelExecutionConfiguration,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            self.launch_with_raw_stream(
                stream.raw_handle(),
                execution_configuration,
                kernel_parameters,
            )
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a limit the driver does not set.
    pub fn set_max_dynamic_shared_memory_bytes(self, bytes: c_int) -> Result<(), CudaDriverError> {
        CudaStatus::result_of(
            unsafe {
                cu_func_set_attribute(self.handle, MAX_DYNAMIC_SHARED_SIZE_BYTES_ATTRIBUTE, bytes)
            },
            CudaDriverError::FunctionDynamicSharedMemoryLimitNotSet,
        )
    }

    fn launch_with_raw_stream(
        self,
        stream: *mut c_void,
        CudaKernelExecutionConfiguration {
            block_count_x,
            block_count_y,
            threads_per_block,
            dynamic_shared_memory_bytes,
        }: CudaKernelExecutionConfiguration,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), CudaDriverError> {
        let mut programmatic_stream_serialization =
            ProgrammaticStreamSerializationAttribute::allowed();
        let launch_config = CuLaunchConfig {
            grid_dimension_x: block_count_x,
            grid_dimension_y: block_count_y,
            grid_dimension_z: 1,
            block_dimension_x: threads_per_block,
            block_dimension_y: 1,
            block_dimension_z: 1,
            shared_memory_bytes: dynamic_shared_memory_bytes,
            stream,
            attributes: &raw mut programmatic_stream_serialization,
            attribute_count: 1,
        };

        CudaStatus::result_of(
            unsafe {
                cu_launch_kernel_ex(
                    &raw const launch_config,
                    self.handle,
                    kernel_parameters.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            CudaDriverError::FunctionNotLaunched,
        )
    }
}
