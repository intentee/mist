use std::ffi::CStr;
use std::ffi::c_char;
use std::ffi::c_uint;
use std::ffi::c_void;
use std::ptr;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_driver_error::CudaDriverError;
use crate::cuda_function::CudaFunction;
use crate::cuda_status::CudaStatus;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuModuleGetFunction"]
    fn cu_module_get_function(
        function: *mut *mut c_void,
        module: *mut c_void,
        name: *const c_char,
    ) -> c_uint;
    #[link_name = "cuModuleGetGlobal_v2"]
    fn cu_module_get_global(
        device_pointer: *mut u64,
        byte_count: *mut usize,
        module: *mut c_void,
        name: *const c_char,
    ) -> c_uint;
    #[link_name = "cuModuleLoadData"]
    fn cu_module_load_data(module: *mut *mut c_void, image: *const c_void) -> c_uint;
    #[link_name = "cuModuleUnload"]
    fn cu_module_unload(module: *mut c_void) -> c_uint;
}

#[derive(Debug)]
pub struct CudaModule {
    handle: *mut c_void,
}

unsafe impl Send for CudaModule {}

unsafe impl Sync for CudaModule {}

impl CudaModule {
    /// Loads a cubin into the current context.
    ///
    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of an image the driver does not load.
    pub fn loaded(cubin: &[u8]) -> Result<Self, CudaDriverError> {
        let mut handle: *mut c_void = ptr::null_mut();

        CudaStatus::result_of(
            unsafe { cu_module_load_data(&raw mut handle, cubin.as_ptr().cast()) },
            CudaDriverError::ModuleNotLoaded,
        )
        .map(|()| Self { handle })
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a function the module does not hold.
    pub fn function(&self, name: &CStr) -> Result<CudaFunction, CudaDriverError> {
        let mut handle: *mut c_void = ptr::null_mut();

        CudaStatus::result_of(
            unsafe { cu_module_get_function(&raw mut handle, self.handle, name.as_ptr()) },
            CudaDriverError::ModuleFunctionNotFound,
        )
        .map(|()| CudaFunction { handle })
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a global the module does not hold.
    pub fn global(&self, name: &CStr) -> Result<CudaDeviceRegion, CudaDriverError> {
        let mut device_pointer: u64 = 0;
        let mut byte_count: usize = 0;

        CudaStatus::result_of(
            unsafe {
                cu_module_get_global(
                    &raw mut device_pointer,
                    &raw mut byte_count,
                    self.handle,
                    name.as_ptr(),
                )
            },
            CudaDriverError::ModuleGlobalNotFound,
        )
        .map(|()| CudaDeviceRegion {
            device_pointer,
            byte_count,
        })
    }

    /// Unloads the module from the current context.
    ///
    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a module the driver does not unload.
    pub fn unload(self) -> Result<(), CudaDriverError> {
        CudaStatus::result_of(
            unsafe { cu_module_unload(self.handle) },
            CudaDriverError::ModuleNotUnloaded,
        )
    }
}
