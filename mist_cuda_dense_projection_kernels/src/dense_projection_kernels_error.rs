use std::num::NonZeroU32;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_tensor_map_byte_rows::CudaTensorMapByteRows;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;
use mist_cuda_projection_tile_shapes::projection_tile_shapes_error::ProjectionTileShapesError;

use crate::dense_projection_buffer_argument::DenseProjectionBufferArgument;
use crate::dense_projection_kernel::DenseProjectionKernel;

#[derive(Debug, Error)]
pub enum DenseProjectionKernelsError {
    #[error("a buffer argument of a dense projection launch cannot be used")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<DenseProjectionBufferArgument>),
    #[error("a dense projection launch does not fit its tile shapes")]
    LaunchOutsideTileShapes(#[source] ProjectionTileShapesError<DenseProjectionKernel>),
    #[error(
        "the operands of {kernel:?} are not 16-byte aligned rows, which its tensor-core tiles stage"
    )]
    MmaOperandsNotVectorAligned { kernel: DenseProjectionKernel },
    #[error("a tensor map of {byte_rows:?} cannot be encoded")]
    TensorMapNotEncoded {
        byte_rows: CudaTensorMapByteRows,
        source: CudaDriverError,
    },
    #[error("a tensor map region's byte count does not fit 64 bits")]
    TensorMapRegionByteCountExceedsU64(#[source] TryFromIntError),
    #[error(
        "the BF16 rows of a paired projection of {input_column_count} columns do not fit 32 bits of bytes"
    )]
    PairedBf16RowBytesExceedU32 { input_column_count: NonZeroU32 },
    #[error(
        "the BF16 rows of a linear projection of {input_column_count} columns do not fit 32 bits of bytes"
    )]
    LinearRowsRowBytesExceedU32 { input_column_count: NonZeroU32 },
    #[error(
        "the BF16 rows of a split-output projection of {input_column_count} columns do not fit 32 bits of bytes"
    )]
    SplitOutputLinearRowsRowBytesExceedU32 { input_column_count: NonZeroU32 },
    #[error(
        "the BF16 linear projection tiles staged by TMA were launched without their tensor maps"
    )]
    LinearRowsTensorMapsAbsent,
    #[error(
        "the BF16 split-output projection tiles staged by TMA were launched without their tensor maps"
    )]
    SplitOutputLinearRowsTensorMapsAbsent,
    #[error("the NVFP4 projection tiles staged by TMA were launched without their tensor maps")]
    Nvfp4LinearTensorMapsAbsent,
    #[error("a dense projection kernel cannot be run")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<DenseProjectionKernel>),
    #[error("the dense projection kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<DenseProjectionKernel>),
    #[error("the dense projection kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<DenseProjectionKernel>),
}
