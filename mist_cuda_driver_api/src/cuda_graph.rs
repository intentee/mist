use std::ffi::c_uint;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr;

use crate::cuda_device::CudaDevice;
use crate::cuda_driver_error::CudaDriverError;
use crate::cuda_executable_graph::CudaExecutableGraph;
use crate::cuda_status::CudaStatus;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuGraphDestroy"]
    fn cu_graph_destroy(graph: *mut c_void) -> c_uint;
    #[link_name = "cuGraphInstantiateWithFlags"]
    fn cu_graph_instantiate_with_flags(
        executable_graph: *mut *mut c_void,
        graph: *mut c_void,
        flags: u64,
    ) -> c_uint;
}

/// Captured CUDA graph returned by [`crate::cuda_stream::CudaStream::end_capture`].
///
/// May be destroyed independently of any [`CudaExecutableGraph`] instantiated from it. Dropping destroys the handle without surfacing errors; call [`Self::destroy`] on the owning [`CudaDevice`] to check status.
#[derive(Debug)]
pub struct CudaGraph {
    handle: *mut c_void,
    context: *mut c_void,
}

unsafe impl Send for CudaGraph {}

unsafe impl Sync for CudaGraph {}

impl CudaGraph {
    pub(crate) const fn from_raw_handle(handle: *mut c_void, context: *mut c_void) -> Self {
        Self { handle, context }
    }

    /// Destroys the captured graph on its owning `device` and returns any driver error.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or destruction fails.
    pub fn destroy(self, device: &CudaDevice) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            let destroyed = ManuallyDrop::new(self);

            CudaStatus::result_of(
                unsafe { cu_graph_destroy(destroyed.handle) },
                CudaDriverError::GraphNotDestroyed,
            )
        })
    }

    /// Instantiates the captured graph into a [`CudaExecutableGraph`] on its owning `device`.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or instantiation fails.
    pub fn instantiate(&self, device: &CudaDevice) -> Result<CudaExecutableGraph, CudaDriverError> {
        device.make_current().and_then(|()| {
            let mut exec_handle: *mut c_void = ptr::null_mut();

            CudaStatus::result_of(
                unsafe { cu_graph_instantiate_with_flags(&raw mut exec_handle, self.handle, 0) },
                CudaDriverError::GraphNotInstantiated,
            )
            .map(|()| CudaExecutableGraph::from_raw_handle(exec_handle, device.raw_context()))
        })
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        CudaDevice::set_raw_context_current(self.context);
        let _: c_uint = unsafe { cu_graph_destroy(self.handle) };
    }
}
