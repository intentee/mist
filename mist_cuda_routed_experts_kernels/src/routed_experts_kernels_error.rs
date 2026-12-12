use thiserror::Error;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_tensor_map_byte_rows::CudaTensorMapByteRows;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;
use mist_cuda_projection_tile_shapes::projection_tile_shapes_error::ProjectionTileShapesError;
use mist_cuda_quantized_activation_row_formats::quantized_activation_row_formats_error::QuantizedActivationRowFormatsError;

use crate::routed_experts_buffer_argument::RoutedExpertsBufferArgument;
use crate::routed_experts_kernel::RoutedExpertsKernel;

#[derive(Debug, Error)]
pub enum RoutedExpertsKernelsError {
    #[error("a buffer argument of a routed-experts launch cannot be used")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<RoutedExpertsBufferArgument>),
    #[error(
        "the expert kernels route {experts_per_token} of {expert_count} experts per token, but hold at most {max_experts_per_token} of {max_expert_count}"
    )]
    ExpertRoutingPastKernelLimits {
        expert_count: u32,
        experts_per_token: u32,
        max_expert_count: u32,
        max_experts_per_token: u32,
    },
    #[error(
        "swiglu_and_quantize_nvfp4_grouped_rows loads whole vectors and stores whole code vectors, so {argument:?} must start, and its rows and first column must fall, on vector-load boundaries"
    )]
    SwigluAndQuantizeNvfp4GroupedRowsArgumentNotVectorAligned {
        argument: RoutedExpertsBufferArgument,
    },
    #[error(
        "an NVFP4 expert projection shares each accumulator scale among {output_columns_per_accumulator_scale} of its {output_column_count} output columns, which is not a whole number of tiles of {tile_column_count} columns dividing them"
    )]
    Nvfp4ExpertAccumulatorScaleColumnsNotWholeColumnTiles {
        output_columns_per_accumulator_scale: u32,
        output_column_count: u32,
        tile_column_count: u32,
    },
    #[error("quantized activation rows of a routed-experts launch cannot be used")]
    QuantizedActivationRowsRejected(
        #[source] QuantizedActivationRowFormatsError<RoutedExpertsBufferArgument>,
    ),
    #[error("an NVFP4 expert projection does not fit its tile shapes")]
    ExpertProjectionOutsideTileShapes(#[source] ProjectionTileShapesError<RoutedExpertsKernel>),
    #[error("a routed-experts tensor map of {byte_rows:?} cannot be encoded")]
    TensorMapNotEncoded {
        byte_rows: CudaTensorMapByteRows,
        source: CudaDriverError,
    },
    #[error("the CUDA device multiprocessor count cannot be queried")]
    MultiprocessorCountNotQueried(#[source] CudaDriverError),
    #[error("a routed-experts kernel cannot be run")]
    KernelNotRun(#[source] LoadedCudaKernelFamilyError<RoutedExpertsKernel>),
    #[error("the routed-experts kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<RoutedExpertsKernel>),
    #[error("the routed-experts kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<RoutedExpertsKernel>),
}
