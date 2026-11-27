use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_kernels::kernel_buffer_argument::KernelBufferArgument;
use mist_cuda_kernels::launch_schedule_builder::LaunchScheduleBuilder;
use mist_cuda_kernels::round_count::RoundCount;
use mist_cuda_kernels::round_counts::RoundCounts;
use mist_cuda_kernels::scheduled_launch::ScheduledLaunch;

#[test]
fn scheduled_launch_its_buffers_cannot_hold_at_capacity_is_rejected() {
    let mut schedule = LaunchScheduleBuilder::new(RoundCounts {
        tokens: NonZeroU32::new(3).unwrap(),
        sequences: NonZeroU32::MIN,
        page_table_entries: NonZeroU32::MIN,
    });

    assert!(matches!(
        schedule.push(ScheduledLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
            embedding_rows: CudaDeviceRegion {
                device_pointer: 0,
                byte_count: 24,
            },
            embedding_row_count: RoundCount::Fixed(NonZeroU32::new(4).unwrap()),
            column_count: NonZeroU32::new(3).unwrap(),
            token_ids: CudaDeviceRegion {
                device_pointer: 0,
                byte_count: 12,
            },
            token_count: RoundCount::TokenMultiple(NonZeroU32::MIN),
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
