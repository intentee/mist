use std::ffi::c_int;
use std::ffi::c_uint;
use std::ffi::c_void;
use std::ptr;

use crate::cu_launch_config::CuLaunchConfig;
use crate::cuda_driver_error::CudaDriverError;
use crate::cuda_kernel_execution_configuration::CudaKernelExecutionConfiguration;
use crate::cuda_status::CudaStatus;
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
            stream: ptr::null_mut(),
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
}
