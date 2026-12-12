use std::ffi::c_uint;
use std::ffi::c_void;
use std::mem::ManuallyDrop;

use crate::cuda_device::CudaDevice;
use crate::cuda_driver_error::CudaDriverError;
use crate::cuda_status::CudaStatus;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuGraphExecDestroy"]
    fn cu_graph_exec_destroy(executable_graph: *mut c_void) -> c_uint;
}

/// Instantiated CUDA executable graph created by [`crate::cuda_graph::CudaGraph::instantiate`].
///
/// Dropping destroys the handle on the current thread without surfacing errors; call [`Self::destroy`] on the owning [`CudaDevice`] to check status.
#[derive(Debug)]
pub struct CudaExecutableGraph {
    handle: *mut c_void,
    context: *mut c_void,
}

unsafe impl Send for CudaExecutableGraph {}

unsafe impl Sync for CudaExecutableGraph {}

impl CudaExecutableGraph {
    pub(crate) const fn from_raw_handle(handle: *mut c_void, context: *mut c_void) -> Self {
        Self { handle, context }
    }

    /// Destroys the executable graph on its owning `device` and returns any driver error.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or destruction fails.
    pub fn destroy(self, device: &CudaDevice) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            let destroyed = ManuallyDrop::new(self);

            CudaStatus::result_of(
                unsafe { cu_graph_exec_destroy(destroyed.handle) },
                CudaDriverError::ExecutableGraphNotDestroyed,
            )
        })
    }

    pub(crate) const fn raw_handle(&self) -> *mut c_void {
        self.handle
    }
}

impl Drop for CudaExecutableGraph {
    fn drop(&mut self) {
        CudaDevice::set_raw_context_current(self.context);
        let _: c_uint = unsafe { cu_graph_exec_destroy(self.handle) };
    }
}
