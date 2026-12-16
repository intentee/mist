use std::ffi::CStr;
use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_uint;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::ptr;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_compute_capability::CudaComputeCapability;
use crate::cuda_device_allocation::CudaDeviceAllocation;
use crate::cuda_device_properties::CudaDeviceProperties;
use crate::cuda_driver_error::CudaDriverError;
use crate::cuda_status::CudaStatus;
use crate::cuda_version::CudaVersion;

/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` = 75 in CUDA 13.2's `cuda.h`.
const COMPUTE_CAPABILITY_MAJOR_ATTRIBUTE: c_int = 75;
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR` = 76 in CUDA 13.2's `cuda.h`.
const COMPUTE_CAPABILITY_MINOR_ATTRIBUTE: c_int = 76;
/// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` = 16 in CUDA 13.2's `cuda.h`.
const MULTIPROCESSOR_COUNT_ATTRIBUTE: c_int = 16;
/// `CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE` = 36 (in kHz) in CUDA 13.2's `cuda.h`.
const MEMORY_CLOCK_RATE_ATTRIBUTE: c_int = 36;
/// `CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH` = 37 (in bits) in CUDA 13.2's `cuda.h`.
const GLOBAL_MEMORY_BUS_WIDTH_ATTRIBUTE: c_int = 37;
/// `CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE` = 38 (in bytes) in CUDA 13.2's `cuda.h`.
const L2_CACHE_SIZE_ATTRIBUTE: c_int = 38;
/// `CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR` = 39 in CUDA 13.2's `cuda.h`.
const MAX_THREADS_PER_MULTIPROCESSOR_ATTRIBUTE: c_int = 39;
/// Converts `(clock_khz * bus_width_bits)` to DDR/GDDR bytes/s: `1_000 * 2 / 8 = 250`.
const DDR_KHZ_BITS_TO_BYTES_PER_SECOND: u64 = 250;
/// Bytes of the buffer `cuDeviceGetName` fills: the 256-byte `name` of the runtime's `cudaDeviceProp` in CUDA 13.2's `driver_types.h`.
const DEVICE_NAME_CAPACITY: usize = 256;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuCtxSetCurrent"]
    fn cu_ctx_set_current(context: *mut c_void) -> c_uint;
    #[link_name = "cuCtxSynchronize"]
    fn cu_ctx_synchronize() -> c_uint;
    #[link_name = "cuDeviceGet"]
    fn cu_device_get(device: *mut c_int, ordinal: c_int) -> c_uint;
    #[link_name = "cuDeviceGetCount"]
    fn cu_device_get_count(count: *mut c_int) -> c_uint;
    #[link_name = "cuDeviceGetAttribute"]
    fn cu_device_get_attribute(value: *mut c_int, attribute: c_int, device: c_int) -> c_uint;
    #[link_name = "cuDeviceGetName"]
    fn cu_device_get_name(name: *mut c_char, length: c_int, device: c_int) -> c_uint;
    #[link_name = "cuDevicePrimaryCtxGetState"]
    fn cu_device_primary_ctx_get_state(
        device: c_int,
        flags: *mut c_uint,
        active: *mut c_int,
    ) -> c_uint;
    #[link_name = "cuDevicePrimaryCtxRelease_v2"]
    fn cu_device_primary_ctx_release(device: c_int) -> c_uint;
    #[link_name = "cuDevicePrimaryCtxRetain"]
    fn cu_device_primary_ctx_retain(context: *mut *mut c_void, device: c_int) -> c_uint;
    #[link_name = "cuDeviceTotalMem_v2"]
    fn cu_device_total_mem(bytes: *mut usize, device: c_int) -> c_uint;
    #[link_name = "cuDriverGetVersion"]
    fn cu_driver_get_version(driver_cuda_version: *mut c_int) -> c_uint;
    #[link_name = "cuInit"]
    fn cu_init(flags: c_uint) -> c_uint;
    #[link_name = "cuMemAlloc_v2"]
    fn cu_mem_alloc(device_pointer: *mut u64, byte_count: usize) -> c_uint;
    #[link_name = "cuMemFree_v2"]
    fn cu_mem_free(device_pointer: u64) -> c_uint;
    #[link_name = "cuMemcpyDtoD_v2"]
    fn cu_memcpy_dtod(
        destination_device_pointer: u64,
        source_device_pointer: u64,
        byte_count: usize,
    ) -> c_uint;
    #[link_name = "cuMemcpyDtoH_v2"]
    fn cu_memcpy_dtoh(host_pointer: *mut c_void, device_pointer: u64, byte_count: usize) -> c_uint;
    #[link_name = "cuMemcpyHtoD_v2"]
    fn cu_memcpy_htod(
        device_pointer: u64,
        host_pointer: *const c_void,
        byte_count: usize,
    ) -> c_uint;
    #[link_name = "cuMemsetD8_v2"]
    fn cu_memset_d8(device_pointer: u64, value: u8, byte_count: usize) -> c_uint;
}

#[derive(Debug)]
pub struct CudaDevice {
    device: c_int,
    context: *mut c_void,
}

unsafe impl Send for CudaDevice {}

unsafe impl Sync for CudaDevice {}

impl CudaDevice {
    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a driver that cannot be initialized, of an ordinal that names no device, or of a primary context that cannot be retained.
    pub fn open(ordinal: i32) -> Result<Self, CudaDriverError> {
        CudaStatus::result_of(unsafe { cu_init(0) }, CudaDriverError::DriverNotInitialized)
            .and_then(|()| Self::retained(ordinal))
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a driver that cannot be initialized or count its devices, of a visible device count other than one, of the visible device that cannot be obtained, or of a primary context that cannot be retained.
    pub fn open_only_visible() -> Result<Self, CudaDriverError> {
        Self::only_visible_ordinal().and_then(Self::retained)
    }

    fn retained(ordinal: i32) -> Result<Self, CudaDriverError> {
        let mut device: c_int = 0;

        CudaStatus::result_of(
            unsafe { cu_device_get(&raw mut device, ordinal) },
            |status| CudaDriverError::DeviceNotOpenable { ordinal, status },
        )
        .and_then(|()| {
            let mut context: *mut c_void = ptr::null_mut();

            CudaStatus::result_of(
                unsafe { cu_device_primary_ctx_retain(&raw mut context, device) },
                CudaDriverError::PrimaryContextNotRetained,
            )
            .map(|()| Self { device, context })
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a context that cannot be made current or of memory the device cannot hold.
    pub fn allocate_memory(
        &self,
        byte_count: usize,
    ) -> Result<CudaDeviceAllocation, CudaDriverError> {
        self.make_current().and_then(|()| {
            let mut device_pointer: u64 = 0;

            CudaStatus::result_of(
                unsafe { cu_mem_alloc(&raw mut device_pointer, byte_count) },
                |status| CudaDriverError::DeviceMemoryNotAllocated { byte_count, status },
            )
            .map(|()| CudaDeviceAllocation {
                region: CudaDeviceRegion {
                    device_pointer,
                    byte_count,
                },
            })
        })
    }

    /// # Errors
    ///
    /// Returns [`CudaDriverError::PrimaryContextNotReleased`] when the driver does not release the primary context.
    pub fn close(self) -> Result<(), CudaDriverError> {
        let closed_device = ManuallyDrop::new(self);

        CudaStatus::result_of(
            unsafe { cu_device_primary_ctx_release(closed_device.device) },
            CudaDriverError::PrimaryContextNotReleased,
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a range outside the allocation, of a context that cannot be made current or of device memory that cannot be read.
    pub fn copy_from_device(
        &self,
        region: &CudaDeviceRegion,
        byte_offset: usize,
        bytes: &mut [u8],
    ) -> Result<(), CudaDriverError> {
        region
            .sub_region(byte_offset, bytes.len())
            .map_err(CudaDriverError::CopyFromDeviceRangeNotCarved)
            .and_then(
                |CudaDeviceRegion {
                     device_pointer: device_address,
                     ..
                 }| {
                    self.make_current().and_then(|()| {
                        CudaStatus::result_of(
                            unsafe {
                                cu_memcpy_dtoh(
                                    bytes.as_mut_ptr().cast(),
                                    device_address,
                                    bytes.len(),
                                )
                            },
                            CudaDriverError::DeviceMemoryNotRead,
                        )
                    })
                },
            )
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a range outside the allocation, of a context that cannot be made current or of device memory that cannot be written.
    pub fn copy_to_device(
        &self,
        region: &CudaDeviceRegion,
        byte_offset: usize,
        bytes: &[u8],
    ) -> Result<(), CudaDriverError> {
        region
            .sub_region(byte_offset, bytes.len())
            .map_err(CudaDriverError::CopyToDeviceRangeNotCarved)
            .and_then(
                |CudaDeviceRegion {
                     device_pointer: device_address,
                     ..
                 }| {
                    self.make_current().and_then(|()| {
                        CudaStatus::result_of(
                            unsafe {
                                cu_memcpy_htod(device_address, bytes.as_ptr().cast(), bytes.len())
                            },
                            CudaDriverError::DeviceMemoryNotWritten,
                        )
                    })
                },
            )
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of regions of different sizes, of a context that cannot be made current or of device memory that cannot be copied.
    pub fn copy_within_device(
        &self,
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
            .and_then(|()| self.make_current())
            .and_then(|()| {
                CudaStatus::result_of(
                    unsafe {
                        cu_memcpy_dtod(
                            destination_device_pointer,
                            source_device_pointer,
                            source_byte_count,
                        )
                    },
                    CudaDriverError::DeviceMemoryNotCopied,
                )
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a context that cannot be made current or of memory that cannot be freed.
    pub fn free_memory(
        &self,
        CudaDeviceAllocation {
            region: CudaDeviceRegion { device_pointer, .. },
        }: CudaDeviceAllocation,
    ) -> Result<(), CudaDriverError> {
        self.make_current().and_then(|()| {
            CudaStatus::result_of(
                unsafe { cu_mem_free(device_pointer) },
                CudaDriverError::DeviceMemoryNotFreed,
            )
        })
    }

    /// # Errors
    ///
    /// Returns [`CudaDriverError::PrimaryContextNotMadeCurrent`] when the driver does not make the primary context current on this thread.
    pub fn make_current(&self) -> Result<(), CudaDriverError> {
        CudaStatus::result_of(
            unsafe { cu_ctx_set_current(self.context) },
            CudaDriverError::PrimaryContextNotMadeCurrent,
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a multiprocessor count the driver does not report or that is not a positive u32.
    pub fn multiprocessor_count(&self) -> Result<NonZeroU32, CudaDriverError> {
        self.attribute(
            MULTIPROCESSOR_COUNT_ATTRIBUTE,
            CudaDriverError::MultiprocessorCountNotQueried,
        )
        .and_then(|multiprocessor_count| {
            u32::try_from(multiprocessor_count)
                .ok()
                .and_then(NonZeroU32::new)
                .ok_or(CudaDriverError::ResidentThreadCapacityNotPositiveU32 {
                    multiprocessor_count,
                    max_threads_per_multiprocessor: 0,
                })
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a device name, compute capability, total memory, hardware attribute, or driver version the driver does not report.
    pub fn properties(&self) -> Result<CudaDeviceProperties, CudaDriverError> {
        self.name().and_then(|name| {
            self.compute_capability().and_then(|compute_capability| {
                self.total_memory_bytes().and_then(|total_memory_bytes| {
                    Self::driver_cuda_version().and_then(|driver_cuda_version| {
                        self.multiprocessor_count()
                            .and_then(|multiprocessor_count| {
                                self.memory_bandwidth_bytes_per_second().and_then(
                                    |memory_bandwidth_bytes_per_second| {
                                        self.l2_cache_bytes().map(|l2_cache_bytes| {
                                            CudaDeviceProperties {
                                                name,
                                                compute_capability,
                                                total_memory_bytes,
                                                driver_cuda_version,
                                                multiprocessor_count,
                                                memory_bandwidth_bytes_per_second,
                                                l2_cache_bytes,
                                            }
                                        })
                                    },
                                )
                            })
                    })
                })
            })
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a multiprocessor count or resident thread limit the driver does not report, or whose product is not a positive u32.
    pub fn resident_thread_capacity(&self) -> Result<NonZeroU32, CudaDriverError> {
        self.attribute(
            MULTIPROCESSOR_COUNT_ATTRIBUTE,
            CudaDriverError::MultiprocessorCountNotQueried,
        )
        .and_then(|multiprocessor_count| {
            self.attribute(
                MAX_THREADS_PER_MULTIPROCESSOR_ATTRIBUTE,
                CudaDriverError::MaxThreadsPerMultiprocessorNotQueried,
            )
            .and_then(|max_threads_per_multiprocessor| {
                let unrepresentable = CudaDriverError::ResidentThreadCapacityNotPositiveU32 {
                    multiprocessor_count,
                    max_threads_per_multiprocessor,
                };

                u32::try_from(multiprocessor_count)
                    .ok()
                    .and_then(|multiprocessor_count| {
                        u32::try_from(max_threads_per_multiprocessor).ok().and_then(
                            |max_threads_per_multiprocessor| {
                                multiprocessor_count.checked_mul(max_threads_per_multiprocessor)
                            },
                        )
                    })
                    .and_then(NonZeroU32::new)
                    .ok_or(unrepresentable)
            })
        })
    }

    /// Waits for the work queued on the device's context.
    ///
    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a context that cannot be made current or of queued work that did not complete.
    pub fn synchronize(&self) -> Result<(), CudaDriverError> {
        self.make_current().and_then(|()| {
            CudaStatus::result_of(
                unsafe { cu_ctx_synchronize() },
                CudaDriverError::ContextNotSynchronized,
            )
        })
    }

    /// # Errors
    ///
    /// Returns [`CudaDriverError::PrimaryContextStillRetained`] when a handle of the only visible device still holds its primary context, or the [`CudaDriverError`] of a driver that cannot be initialized or count its devices, of a visible device count other than one, or of a device or context state that cannot be queried.
    pub fn verify_only_visible_released() -> Result<(), CudaDriverError> {
        Self::only_visible_ordinal().and_then(|ordinal| {
            let mut device: c_int = 0;

            CudaStatus::result_of(
                unsafe { cu_device_get(&raw mut device, ordinal) },
                CudaDriverError::DeviceNotObtainedForReleaseCheck,
            )
            .and_then(|()| {
                let mut flags: c_uint = 0;
                let mut active: c_int = 0;

                CudaStatus::result_of(
                    unsafe {
                        cu_device_primary_ctx_get_state(device, &raw mut flags, &raw mut active)
                    },
                    CudaDriverError::PrimaryContextStateNotQueried,
                )
                .and_then(|()| {
                    (active == 0)
                        .then_some(())
                        .ok_or(CudaDriverError::PrimaryContextStillRetained { ordinal })
                })
            })
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaDriverError`] of a context that cannot be made current or of device memory that cannot be zeroed.
    pub fn zero_memory(
        &self,
        &CudaDeviceRegion {
            device_pointer,
            byte_count,
        }: &CudaDeviceRegion,
    ) -> Result<(), CudaDriverError> {
        self.make_current().and_then(|()| {
            CudaStatus::result_of(
                unsafe { cu_memset_d8(device_pointer, 0, byte_count) },
                CudaDriverError::DeviceMemoryNotZeroed,
            )
        })
    }

    pub(crate) const fn raw_context(&self) -> *mut c_void {
        self.context
    }

    pub(crate) fn set_raw_context_current(context: *mut c_void) {
        let _: c_uint = unsafe { cu_ctx_set_current(context) };
    }

    fn attribute(
        &self,
        attribute: c_int,
        not_queried: fn(CudaStatus) -> CudaDriverError,
    ) -> Result<c_int, CudaDriverError> {
        let mut value: c_int = 0;

        CudaStatus::result_of(
            unsafe { cu_device_get_attribute(&raw mut value, attribute, self.device) },
            not_queried,
        )
        .map(|()| value)
    }

    fn compute_capability(&self) -> Result<CudaComputeCapability, CudaDriverError> {
        self.attribute(
            COMPUTE_CAPABILITY_MAJOR_ATTRIBUTE,
            CudaDriverError::ComputeCapabilityNotQueried,
        )
        .and_then(|major| {
            self.attribute(
                COMPUTE_CAPABILITY_MINOR_ATTRIBUTE,
                CudaDriverError::ComputeCapabilityNotQueried,
            )
            .map(|minor| CudaComputeCapability { major, minor })
        })
    }

    fn compute_memory_bandwidth_bytes_per_second(
        clock_khz: i32,
        bus_width_bits: i32,
    ) -> Result<NonZeroU64, CudaDriverError> {
        let clock_u64 = u64::try_from(clock_khz).ok().ok_or(
            CudaDriverError::InvalidHardwareCapabilityAttribute {
                attribute: "MEMORY_CLOCK_RATE",
                value: clock_khz,
            },
        )?;
        let width_u64 = u64::try_from(bus_width_bits).ok().ok_or(
            CudaDriverError::InvalidHardwareCapabilityAttribute {
                attribute: "GLOBAL_MEMORY_BUS_WIDTH",
                value: bus_width_bits,
            },
        )?;
        clock_u64
            .checked_mul(width_u64)
            .and_then(|product| product.checked_mul(DDR_KHZ_BITS_TO_BYTES_PER_SECOND))
            .and_then(NonZeroU64::new)
            .ok_or(CudaDriverError::InvalidHardwareCapabilityAttribute {
                attribute: "MEMORY_BANDWIDTH_BYTES_PER_SECOND",
                value: clock_khz,
            })
    }

    fn driver_cuda_version() -> Result<CudaVersion, CudaDriverError> {
        let mut encoded_driver_cuda_version: c_int = 0;

        CudaStatus::result_of(
            unsafe { cu_driver_get_version(&raw mut encoded_driver_cuda_version) },
            CudaDriverError::DriverCudaVersionNotQueried,
        )
        .map(|()| CudaVersion::from_driver_encoding(encoded_driver_cuda_version))
    }

    fn l2_cache_bytes(&self) -> Result<u64, CudaDriverError> {
        self.attribute(
            L2_CACHE_SIZE_ATTRIBUTE,
            CudaDriverError::L2CacheSizeNotQueried,
        )
        .and_then(Self::parse_l2_cache_bytes)
    }

    fn memory_bandwidth_bytes_per_second(&self) -> Result<NonZeroU64, CudaDriverError> {
        self.attribute(
            MEMORY_CLOCK_RATE_ATTRIBUTE,
            CudaDriverError::MemoryClockRateNotQueried,
        )
        .and_then(|clock_khz| {
            self.attribute(
                GLOBAL_MEMORY_BUS_WIDTH_ATTRIBUTE,
                CudaDriverError::GlobalMemoryBusWidthNotQueried,
            )
            .and_then(|bus_width_bits| {
                Self::compute_memory_bandwidth_bytes_per_second(clock_khz, bus_width_bits)
            })
        })
    }

    fn name(&self) -> Result<String, CudaDriverError> {
        let mut name = [0_u8; DEVICE_NAME_CAPACITY];

        c_int::try_from(name.len())
            .map_err(CudaDriverError::DeviceNameCapacityExceedsCInt)
            .and_then(|capacity| {
                CudaStatus::result_of(
                    unsafe { cu_device_get_name(name.as_mut_ptr().cast(), capacity, self.device) },
                    CudaDriverError::DeviceNameNotQueried,
                )
            })
            .and_then(|()| {
                CStr::from_bytes_until_nul(&name).map_err(CudaDriverError::DeviceNameNotTerminated)
            })
            .and_then(|name| {
                name.to_str()
                    .map(str::to_owned)
                    .map_err(CudaDriverError::DeviceNameNotUtf8)
            })
    }

    fn only_visible_ordinal() -> Result<i32, CudaDriverError> {
        CudaStatus::result_of(unsafe { cu_init(0) }, CudaDriverError::DriverNotInitialized)
            .and_then(|()| {
                let mut device_count: c_int = 0;

                CudaStatus::result_of(
                    unsafe { cu_device_get_count(&raw mut device_count) },
                    CudaDriverError::VisibleDeviceCountNotQueried,
                )
                .map(|()| device_count)
            })
            .and_then(|device_count| {
                (device_count == 1)
                    .then_some(0)
                    .ok_or(CudaDriverError::VisibleDeviceCountNotOne { device_count })
            })
    }

    fn parse_l2_cache_bytes(bytes: i32) -> Result<u64, CudaDriverError> {
        u64::try_from(bytes)
            .ok()
            .ok_or(CudaDriverError::InvalidHardwareCapabilityAttribute {
                attribute: "L2_CACHE_SIZE",
                value: bytes,
            })
    }

    fn total_memory_bytes(&self) -> Result<usize, CudaDriverError> {
        let mut total_memory_bytes: usize = 0;

        CudaStatus::result_of(
            unsafe { cu_device_total_mem(&raw mut total_memory_bytes, self.device) },
            CudaDriverError::TotalMemoryNotQueried,
        )
        .map(|()| total_memory_bytes)
    }
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        unsafe { cu_device_primary_ctx_release(self.device) };
    }
}

#[cfg(test)]
mod tests {
    use crate::cuda_device::CudaDevice;
    use crate::cuda_driver_error::CudaDriverError;

    #[test]
    fn rejects_invalid_hardware_capability_attributes() {
        assert!(matches!(
            CudaDevice::parse_l2_cache_bytes(-1),
            Err(CudaDriverError::InvalidHardwareCapabilityAttribute {
                attribute: "L2_CACHE_SIZE",
                value: -1,
            })
        ));
        assert!(matches!(
            CudaDevice::compute_memory_bandwidth_bytes_per_second(-5, 512),
            Err(CudaDriverError::InvalidHardwareCapabilityAttribute {
                attribute: "MEMORY_CLOCK_RATE",
                value: -5,
            })
        ));
        assert!(matches!(
            CudaDevice::compute_memory_bandwidth_bytes_per_second(14_001_000, -1),
            Err(CudaDriverError::InvalidHardwareCapabilityAttribute {
                attribute: "GLOBAL_MEMORY_BUS_WIDTH",
                value: -1,
            })
        ));
        assert!(matches!(
            CudaDevice::compute_memory_bandwidth_bytes_per_second(0, 512),
            Err(CudaDriverError::InvalidHardwareCapabilityAttribute {
                attribute: "MEMORY_BANDWIDTH_BYTES_PER_SECOND",
                value: 0,
            })
        ));
    }
}
