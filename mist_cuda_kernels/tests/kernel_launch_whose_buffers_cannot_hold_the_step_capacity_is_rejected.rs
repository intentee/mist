use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_kernels::kernel_buffer_argument::KernelBufferArgument;
use mist_cuda_kernels::kernel_launch::KernelLaunch;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;
use mist_cuda_kernels::per_round_count_expression::PerRoundCountExpression;
use mist_cuda_kernels::per_round_counts::PerRoundCounts;

#[test]
fn kernel_launch_whose_buffers_cannot_hold_the_step_capacity_is_rejected() {
    let mut launch_list_builder = KernelLaunchListBuilder::new(PerRoundCounts {
        tokens: NonZeroU32::new(3).unwrap(),
        sequences: NonZeroU32::MIN,
        page_table_entries: NonZeroU32::MIN,
    });

    assert!(matches!(
        launch_list_builder.push(KernelLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
            embedding_rows: CudaDeviceRegion {
                device_pointer: 0,
                byte_count: 24,
            },
            embedding_row_count: PerRoundCountExpression::Fixed(NonZeroU32::new(4).unwrap()),
            column_count: NonZeroU32::new(3).unwrap(),
            token_ids: CudaDeviceRegion {
                device_pointer: 0,
                byte_count: 12,
            },
            token_count: PerRoundCountExpression::TokensMultipliedBy(NonZeroU32::MIN),
            gathered_rows: CudaDeviceRegion {
                device_pointer: 0,
                byte_count: 17,
            },
        })),
        Err(CudaKernelsError::KernelBufferTooSmall {
            buffer: KernelBufferArgument::GatherEmbeddingRowsGatheredRows,
            required_byte_count: 18,
            allocation_byte_count: 17
        })
    ));
}
