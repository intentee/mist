use std::ffi::c_uint;

use thiserror::Error;

use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;

#[derive(Debug, Error)]
pub enum LoadedCudaKernelFamilyError<TKernel> {
    #[error("the primary context of the device cannot be made current")]
    ContextNotMadeCurrent(#[source] CudaDriverError),
    #[error(
        "the dynamic shared memory size of {bytes} bytes of the {kernel:?} module does not fit a driver attribute value"
    )]
    DynamicSharedMemoryBytesNotRepresentableAsAttributeValue { kernel: TKernel, bytes: c_uint },
    #[error("the dynamic shared memory size symbol of the {kernel:?} module cannot be read")]
    DynamicSharedMemoryBytesNotRead {
        kernel: TKernel,
        source: CudaDriverError,
    },
    #[error("the {kernel:?} module has no dynamic shared memory size symbol")]
    DynamicSharedMemoryBytesSymbolNotFound {
        kernel: TKernel,
        source: CudaDriverError,
    },
    #[error(
        "the dynamic shared memory size symbol of the {kernel:?} module is stored in {symbol_storage_byte_count} bytes, not in the {expected_symbol_storage_byte_count} bytes of one size"
    )]
    DynamicSharedMemoryBytesSymbolStorageSizeMismatch {
        kernel: TKernel,
        symbol_storage_byte_count: usize,
        expected_symbol_storage_byte_count: usize,
    },
    #[error("the {kernel:?} function cannot be allowed {bytes} bytes of dynamic shared memory")]
    DynamicSharedMemoryLimitNotRaised {
        kernel: TKernel,
        bytes: c_uint,
        source: CudaDriverError,
    },
    #[error("the {kernel:?} function is not in its module")]
    FunctionNotFound {
        kernel: TKernel,
        source: CudaDriverError,
    },
    #[error("the {kernel:?} kernel is not among the loaded kernels")]
    KernelAbsentFromLoadedKernels { kernel: TKernel },
    #[error("{kernel:?} did not complete")]
    KernelNotCompleted {
        kernel: TKernel,
        source: CudaDriverError,
    },
    #[error("{kernel:?} cannot be launched")]
    KernelNotLaunched {
        kernel: TKernel,
        source: CudaDriverError,
    },
    #[error("the {kernel:?} module cannot be loaded")]
    ModuleNotLoaded {
        kernel: TKernel,
        source: CudaDriverError,
    },
    #[error("the {kernel:?} module cannot be unloaded")]
    ModuleNotUnloaded {
        kernel: TKernel,
        source: CudaDriverError,
    },
}
