use std::ffi::FromBytesUntilNulError;
use std::num::TryFromIntError;
use std::str::Utf8Error;

use thiserror::Error;

use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;

use crate::cuda_status::CudaStatus;

#[derive(Debug, Error)]
pub enum CudaDriverError {
    #[error("the compute capability of the device cannot be queried: CUDA status {}", .0.code)]
    ComputeCapabilityNotQueried(CudaStatus),
    #[error("the range of device memory to be read cannot be carved from its region")]
    CopyFromDeviceRangeNotCarved(#[source] CudaDeviceRegionError),
    #[error("the range of device memory to be written cannot be carved from its region")]
    CopyToDeviceRangeNotCarved(#[source] CudaDeviceRegionError),
    #[error(
        "copying within the device needs regions of one size, not {source_byte_count} and {destination_byte_count} bytes"
    )]
    CopyWithinDeviceBetweenRegionsOfDifferentSizes {
        source_byte_count: usize,
        destination_byte_count: usize,
    },
    #[error("device memory cannot be copied within the device: CUDA status {}", .0.code)]
    DeviceMemoryNotCopied(CudaStatus),
    #[error("device memory cannot be zeroed: CUDA status {}", .0.code)]
    DeviceMemoryNotZeroed(CudaStatus),
    #[error("the device memory allocation cannot be freed: CUDA status {}", .0.code)]
    DeviceMemoryNotFreed(CudaStatus),
    #[error("the device memory allocation of {byte_count} bytes cannot be made: CUDA status {}", .status.code)]
    DeviceMemoryNotAllocated {
        byte_count: usize,
        status: CudaStatus,
    },
    #[error("the device memory cannot be read: CUDA status {}", .0.code)]
    DeviceMemoryNotRead(CudaStatus),
    #[error("the device memory cannot be written: CUDA status {}", .0.code)]
    DeviceMemoryNotWritten(CudaStatus),
    #[error("the queued work of the current context did not complete: CUDA status {}", .0.code)]
    ContextNotSynchronized(CudaStatus),
    #[error("the function's dynamic shared memory limit cannot be set: CUDA status {}", .0.code)]
    FunctionDynamicSharedMemoryLimitNotSet(CudaStatus),
    #[error("the function cannot be launched: CUDA status {}", .0.code)]
    FunctionNotLaunched(CudaStatus),
    #[error("the module has no such function: CUDA status {}", .0.code)]
    ModuleFunctionNotFound(CudaStatus),
    #[error("the module has no such global: CUDA status {}", .0.code)]
    ModuleGlobalNotFound(CudaStatus),
    #[error("the module cannot be loaded: CUDA status {}", .0.code)]
    ModuleNotLoaded(CudaStatus),
    #[error("the module cannot be unloaded: CUDA status {}", .0.code)]
    ModuleNotUnloaded(CudaStatus),
    #[error("the tensor map cannot be encoded: CUDA status {}", .0.code)]
    TensorMapNotEncoded(CudaStatus),
    #[error("the device name buffer length does not fit the driver's length type")]
    DeviceNameCapacityExceedsCInt(#[source] TryFromIntError),
    #[error("the device name cannot be queried: CUDA status {}", .0.code)]
    DeviceNameNotQueried(CudaStatus),
    #[error("the device name is not terminated")]
    DeviceNameNotTerminated(#[source] FromBytesUntilNulError),
    #[error("the device name is not UTF-8")]
    DeviceNameNotUtf8(#[source] Utf8Error),
    #[error("the device {ordinal} cannot be opened: CUDA status {}", .status.code)]
    DeviceNotOpenable { ordinal: i32, status: CudaStatus },
    #[error("the CUDA driver cannot be initialized: CUDA status {}", .0.code)]
    DriverNotInitialized(CudaStatus),
    #[error("the CUDA version the driver supports cannot be queried: CUDA status {}", .0.code)]
    DriverCudaVersionNotQueried(CudaStatus),
    #[error("the maximum resident threads per multiprocessor cannot be queried: CUDA status {}", .0.code)]
    MaxThreadsPerMultiprocessorNotQueried(CudaStatus),
    #[error("the multiprocessor count of the device cannot be queried: CUDA status {}", .0.code)]
    MultiprocessorCountNotQueried(CudaStatus),
    #[error("the primary context of the device cannot be made current: CUDA status {}", .0.code)]
    PrimaryContextNotMadeCurrent(CudaStatus),
    #[error("the primary context of the device cannot be released: CUDA status {}", .0.code)]
    PrimaryContextNotReleased(CudaStatus),
    #[error("the primary context of the device cannot be retained: CUDA status {}", .0.code)]
    PrimaryContextNotRetained(CudaStatus),
    #[error(
        "the state of the primary context of the device cannot be queried: CUDA status {}",
        .0.code
    )]
    PrimaryContextStateNotQueried(CudaStatus),
    #[error("the primary context of device {ordinal} is still retained by a handle of it")]
    PrimaryContextStillRetained { ordinal: i32 },
    #[error(
        "{multiprocessor_count} multiprocessors of {max_threads_per_multiprocessor} resident threads each are not a positive u32 of resident threads"
    )]
    ResidentThreadCapacityNotPositiveU32 {
        multiprocessor_count: i32,
        max_threads_per_multiprocessor: i32,
    },
    #[error("the total memory of the device cannot be queried: CUDA status {}", .0.code)]
    TotalMemoryNotQueried(CudaStatus),
    #[error(
        "the device whose release is checked cannot be obtained: CUDA status {}",
        .0.code
    )]
    DeviceNotObtainedForReleaseCheck(CudaStatus),
    #[error(
        "{device_count} CUDA devices are visible, not exactly one; select the device with CUDA_VISIBLE_DEVICES"
    )]
    VisibleDeviceCountNotOne { device_count: i32 },
    #[error("the visible CUDA devices cannot be counted: CUDA status {}", .0.code)]
    VisibleDeviceCountNotQueried(CudaStatus),
}
