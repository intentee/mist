use std::ffi::c_uint;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr;

use crate::cuda_device::CudaDevice;
use crate::cuda_driver_error::CudaDriverError;
use crate::cuda_status::CudaStatus;

/// `CU_EVENT_DISABLE_TIMING` = `0x2` in CUDA 13.2's `cuda.h`.
const EVENT_DISABLE_TIMING_FLAG: c_uint = 0x2;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuEventCreate"]
    fn cu_event_create(event: *mut *mut c_void, flags: c_uint) -> c_uint;
    #[link_name = "cuEventDestroy_v2"]
    fn cu_event_destroy(event: *mut c_void) -> c_uint;
    #[link_name = "cuEventSynchronize"]
    fn cu_event_synchronize(event: *mut c_void) -> c_uint;
}

/// Synchronization-only CUDA event (`CU_EVENT_DISABLE_TIMING`).
///
/// Dropping destroys the handle without surfacing errors; call [`Self::destroy`] on the owning [`CudaDevice`] to check status.
#[derive(Debug)]
pub struct CudaEvent {
    handle: *mut c_void,
    context: *mut c_void,
}

unsafe impl Send for CudaEvent {}

unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    /// Creates a synchronization-only event on `device`'s context.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or event creation fails.
    pub fn new(device: &CudaDevice) -> Result<Self, CudaDriverError> {
        device.make_current().and_then(|()| {
            let mut handle: *mut c_void = ptr::null_mut();

            CudaStatus::result_of(
                unsafe { cu_event_create(&raw mut handle, EVENT_DISABLE_TIMING_FLAG) },
                CudaDriverError::EventNotCreated,
            )
            .map(|()| Self {
                handle,
                context: device.raw_context(),
            })
        })
    }

    /// Destroys the event on its owning `device` and returns any driver error.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or destruction fails.
    pub fn destroy(self, device: &CudaDevice) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            let destroyed = ManuallyDrop::new(self);

            CudaStatus::result_of(
                unsafe { cu_event_destroy(destroyed.handle) },
                CudaDriverError::EventNotDestroyed,
            )
        })
    }

    /// Blocks the calling host thread until all work recorded before this event on `device` completes.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or synchronization fails.
    pub fn synchronize(&self, device: &CudaDevice) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            CudaStatus::result_of(
                unsafe { cu_event_synchronize(self.handle) },
                CudaDriverError::EventNotSynchronized,
            )
        })
    }

    pub(crate) const fn raw_handle(&self) -> *mut c_void {
        self.handle
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        CudaDevice::set_raw_context_current(self.context);
        let _: c_uint = unsafe { cu_event_destroy(self.handle) };
    }
}
