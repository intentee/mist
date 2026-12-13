use std::ffi::c_uint;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_device::CudaDevice;
use crate::cuda_driver_error::CudaDriverError;
use crate::cuda_event::CudaEvent;
use crate::cuda_executable_graph::CudaExecutableGraph;
use crate::cuda_graph::CudaGraph;
use crate::cuda_pinned_host_allocation::CudaPinnedHostAllocation;
use crate::cuda_pinned_host_atomic_buffer::CudaPinnedHostAtomicBuffer;
use crate::cuda_status::CudaStatus;

/// `CU_STREAM_NON_BLOCKING` = `0x1` in CUDA 13.2's `cuda.h`.
const STREAM_NON_BLOCKING_FLAG: c_uint = 0x1;
/// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` = `1` in CUDA 13.2's `cuda.h`.
const STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuEventRecord"]
    fn cu_event_record(event: *mut c_void, stream: *mut c_void) -> c_uint;
    #[link_name = "cuGraphLaunch"]
    fn cu_graph_launch(executable_graph: *mut c_void, stream: *mut c_void) -> c_uint;
    #[link_name = "cuMemcpyDtoDAsync_v2"]
    fn cu_memcpy_dtod_async(
        destination_device_pointer: u64,
        source_device_pointer: u64,
        byte_count: usize,
        stream: *mut c_void,
    ) -> c_uint;
    #[link_name = "cuMemcpyDtoHAsync_v2"]
    fn cu_memcpy_dtoh_async(
        host_pointer: *mut c_void,
        device_pointer: u64,
        byte_count: usize,
        stream: *mut c_void,
    ) -> c_uint;
    #[link_name = "cuMemcpyHtoDAsync_v2"]
    fn cu_memcpy_htod_async(
        device_pointer: u64,
        host_pointer: *const c_void,
        byte_count: usize,
        stream: *mut c_void,
    ) -> c_uint;
    #[link_name = "cuMemsetD8Async"]
    fn cu_memset_d8_async(
        device_pointer: u64,
        value: u8,
        byte_count: usize,
        stream: *mut c_void,
    ) -> c_uint;
    #[link_name = "cuStreamBeginCapture_v2"]
    fn cu_stream_begin_capture(stream: *mut c_void, mode: c_uint) -> c_uint;
    #[link_name = "cuStreamCreate"]
    fn cu_stream_create(stream: *mut *mut c_void, flags: c_uint) -> c_uint;
    #[link_name = "cuStreamDestroy_v2"]
    fn cu_stream_destroy(stream: *mut c_void) -> c_uint;
    #[link_name = "cuStreamEndCapture"]
    fn cu_stream_end_capture(stream: *mut c_void, graph: *mut *mut c_void) -> c_uint;
    #[link_name = "cuStreamSynchronize"]
    fn cu_stream_synchronize(stream: *mut c_void) -> c_uint;
    #[link_name = "cuStreamWaitEvent"]
    fn cu_stream_wait_event(stream: *mut c_void, event: *mut c_void, flags: c_uint) -> c_uint;
}

/// Non-blocking CUDA execution stream (`CU_STREAM_NON_BLOCKING`).
///
/// Every method requires the owning [`CudaDevice`]. Dropping destroys the handle without surfacing errors; call [`Self::destroy`] to check status.
#[derive(Debug)]
pub struct CudaStream {
    handle: *mut c_void,
    context: *mut c_void,
}

unsafe impl Send for CudaStream {}

unsafe impl Sync for CudaStream {}

impl CudaStream {
    /// Creates a non-blocking CUDA stream on `device`'s context.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or stream creation fails.
    pub fn new(device: &CudaDevice) -> Result<Self, CudaDriverError> {
        device.make_current().and_then(|()| {
            let mut handle: *mut c_void = ptr::null_mut();

            CudaStatus::result_of(
                unsafe { cu_stream_create(&raw mut handle, STREAM_NON_BLOCKING_FLAG) },
                CudaDriverError::StreamNotCreated,
            )
            .map(|()| Self {
                handle,
                context: device.raw_context(),
            })
        })
    }

    /// Begins thread-local CUDA graph capture on this stream.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or capture fails to start.
    pub fn begin_capture(&self, device: &CudaDevice) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            CudaStatus::result_of(
                unsafe { cu_stream_begin_capture(self.handle, STREAM_CAPTURE_MODE_THREAD_LOCAL) },
                CudaDriverError::StreamCaptureNotStarted,
            )
        })
    }

    /// Queues an asynchronous whole-region device copy from `(source, destination)` on this stream.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when region sizes differ, `device` cannot be made current, or enqueue fails.
    pub fn copy_device_to_device_async(
        &self,
        device: &CudaDevice,
        &CudaDeviceRegion {
            device_pointer: source_device_pointer,
            byte_count: source_byte_count,
        }: &CudaDeviceRegion,
        &CudaDeviceRegion {
            device_pointer: destination_device_pointer,
            byte_count: destination_byte_count,
        }: &CudaDeviceRegion,
    ) -> Result<(), CudaDriverError> {
        (source_byte_count == destination_byte_count)
            .then_some(())
            .ok_or(
                CudaDriverError::CopyWithinDeviceBetweenRegionsOfDifferentSizes {
                    source_byte_count,
                    destination_byte_count,
                },
            )
            .and_then(|()| device.make_current())
            .and_then(|()| {
                CudaStatus::result_of(
                    unsafe {
                        cu_memcpy_dtod_async(
                            destination_device_pointer,
                            source_device_pointer,
                            source_byte_count,
                            self.handle,
                        )
                    },
                    CudaDriverError::DeviceMemoryNotCopied,
                )
            })
    }

    /// Queues an asynchronous device-to-pinned-host copy on this stream.
    ///
    /// The caller must keep `destination` alive and avoid reading or writing its target range until this stream or a recorded event synchronizes.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when either range is out of bounds, `device` cannot be made current, or enqueue fails.
    pub fn copy_device_to_pinned_host_async(
        &self,
        device: &CudaDevice,
        source: &CudaDeviceRegion,
        source_byte_offset: usize,
        destination: &mut CudaPinnedHostAllocation,
        destination_byte_offset: usize,
        byte_count: usize,
    ) -> Result<(), CudaDriverError> {
        source
            .sub_region(source_byte_offset, byte_count)
            .map_err(CudaDriverError::CopyFromDeviceRangeNotCarved)
            .and_then(
                |CudaDeviceRegion {
                     device_pointer: source_device_pointer,
                     ..
                 }| {
                    destination
                        .checked_mut_byte_offset_pointer(destination_byte_offset, byte_count)
                        .and_then(|destination_host_pointer| {
                            device.make_current().and_then(|()| {
                                CudaStatus::result_of(
                                    unsafe {
                                        cu_memcpy_dtoh_async(
                                            destination_host_pointer,
                                            source_device_pointer,
                                            byte_count,
                                            self.handle,
                                        )
                                    },
                                    CudaDriverError::DeviceMemoryNotRead,
                                )
                            })
                        })
                },
            )
    }

    /// Queues an asynchronous pinned-atomic-host-to-device copy on this stream.
    ///
    /// The caller must keep `source` alive and unmodified in its source range until this stream or a recorded event synchronizes.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when either range is out of bounds, `device` cannot be made current, or enqueue fails.
    pub fn copy_pinned_atomic_host_to_device_async(
        &self,
        device: &CudaDevice,
        source: &CudaPinnedHostAtomicBuffer,
        source_byte_offset: usize,
        destination: &CudaDeviceRegion,
        destination_byte_offset: usize,
        byte_count: usize,
    ) -> Result<(), CudaDriverError> {
        source
            .checked_byte_offset_pointer(source_byte_offset, byte_count)
            .and_then(|source_host_pointer| {
                self.enqueue_htod_async(
                    device,
                    source_host_pointer,
                    destination,
                    destination_byte_offset,
                    byte_count,
                )
            })
    }

    /// Queues an asynchronous pinned-host-to-device copy on this stream.
    ///
    /// The caller must keep `source` alive and unmodified in its source range until this stream or a recorded event synchronizes.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when either range is out of bounds, `device` cannot be made current, or enqueue fails.
    pub fn copy_pinned_host_to_device_async(
        &self,
        device: &CudaDevice,
        source: &CudaPinnedHostAllocation,
        source_byte_offset: usize,
        destination: &CudaDeviceRegion,
        destination_byte_offset: usize,
        byte_count: usize,
    ) -> Result<(), CudaDriverError> {
        source
            .checked_byte_offset_pointer(source_byte_offset, byte_count)
            .and_then(|source_host_pointer| {
                self.enqueue_htod_async(
                    device,
                    source_host_pointer,
                    destination,
                    destination_byte_offset,
                    byte_count,
                )
            })
    }

    /// Destroys the stream on its owning `device` and returns any driver error.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or destruction fails.
    pub fn destroy(self, device: &CudaDevice) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            let destroyed = ManuallyDrop::new(self);

            CudaStatus::result_of(
                unsafe { cu_stream_destroy(destroyed.handle) },
                CudaDriverError::StreamNotDestroyed,
            )
        })
    }

    /// Ends CUDA graph capture on this stream and returns the captured [`CudaGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or ending capture fails.
    pub fn end_capture(&self, device: &CudaDevice) -> Result<CudaGraph, CudaDriverError> {
        device.make_current().and_then(|()| {
            let mut graph_handle: *mut c_void = ptr::null_mut();

            CudaStatus::result_of(
                unsafe { cu_stream_end_capture(self.handle, &raw mut graph_handle) },
                CudaDriverError::StreamCaptureNotEnded,
            )
            .map(|()| CudaGraph::from_raw_handle(graph_handle, device.raw_context()))
        })
    }

    /// Launches an instantiated [`CudaExecutableGraph`] on this stream.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or launch fails.
    pub fn launch_graph(
        &self,
        device: &CudaDevice,
        executable_graph: &CudaExecutableGraph,
    ) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            CudaStatus::result_of(
                unsafe { cu_graph_launch(executable_graph.raw_handle(), self.handle) },
                CudaDriverError::GraphNotLaunched,
            )
        })
    }

    /// Records `event` after all work previously queued on this stream.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or recording fails.
    pub fn record_event(
        &self,
        device: &CudaDevice,
        event: &CudaEvent,
    ) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            CudaStatus::result_of(
                unsafe { cu_event_record(event.raw_handle(), self.handle) },
                CudaDriverError::EventNotRecorded,
            )
        })
    }

    /// Blocks the calling host thread until all work queued on this stream completes.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or synchronization fails.
    pub fn synchronize(&self, device: &CudaDevice) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            CudaStatus::result_of(
                unsafe { cu_stream_synchronize(self.handle) },
                CudaDriverError::StreamNotSynchronized,
            )
        })
    }

    /// Makes future work queued on this stream wait until `event` completes.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or enqueuing the wait fails.
    pub fn wait_event(
        &self,
        device: &CudaDevice,
        event: &CudaEvent,
    ) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            CudaStatus::result_of(
                unsafe { cu_stream_wait_event(self.handle, event.raw_handle(), 0) },
                CudaDriverError::StreamEventWaitNotEnqueued,
            )
        })
    }

    /// Queues an asynchronous zero-fill of `region` on this stream.
    ///
    /// # Errors
    ///
    /// Returns [`CudaDriverError`] when `device` cannot be made current or enqueuing the memset fails.
    pub fn zero_memory_async(
        &self,
        device: &CudaDevice,
        &CudaDeviceRegion {
            device_pointer,
            byte_count,
        }: &CudaDeviceRegion,
    ) -> Result<(), CudaDriverError> {
        device.make_current().and_then(|()| {
            CudaStatus::result_of(
                unsafe { cu_memset_d8_async(device_pointer, 0, byte_count, self.handle) },
                CudaDriverError::DeviceMemoryNotZeroed,
            )
        })
    }

    pub(crate) const fn raw_handle(&self) -> *mut c_void {
        self.handle
    }

    fn enqueue_htod_async(
        &self,
        device: &CudaDevice,
        source_host_pointer: *const c_void,
        destination: &CudaDeviceRegion,
        destination_byte_offset: usize,
        byte_count: usize,
    ) -> Result<(), CudaDriverError> {
        destination
            .sub_region(destination_byte_offset, byte_count)
            .map_err(CudaDriverError::CopyToDeviceRangeNotCarved)
            .and_then(
                |CudaDeviceRegion {
                     device_pointer: destination_device_pointer,
                     ..
                 }| {
                    device.make_current().and_then(|()| {
                        CudaStatus::result_of(
                            unsafe {
                                cu_memcpy_htod_async(
                                    destination_device_pointer,
                                    source_host_pointer,
                                    byte_count,
                                    self.handle,
                                )
                            },
                            CudaDriverError::DeviceMemoryNotWritten,
                        )
                    })
                },
            )
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        CudaDevice::set_raw_context_current(self.context);
        let _: c_uint = unsafe { cu_stream_synchronize(self.handle) };
        let _: c_uint = unsafe { cu_stream_destroy(self.handle) };
    }
}
