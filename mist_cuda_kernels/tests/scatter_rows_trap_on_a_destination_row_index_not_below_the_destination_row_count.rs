use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_kernels::cuda_kernel::CudaKernel;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::scatter_rows::ScatterRows;

#[test]
fn scatter_rows_trap_on_a_destination_row_index_not_below_the_destination_row_count() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let rows_allocation = device.allocate_memory(6).unwrap();
    let destination_row_indices_allocation = device.allocate_memory(4).unwrap();
    let destination_rows_allocation = device.allocate_memory(12).unwrap();

    device
        .copy_to_device(&destination_row_indices_allocation, 0, &2_u32.to_le_bytes())
        .unwrap();

    assert!(matches!(
        kernels.scatter_rows(ScatterRows {
            rows: *rows_allocation,
            row_count: NonZeroU32::MIN,
            column_count: NonZeroU32::new(3).unwrap(),
            destination_row_indices: *destination_row_indices_allocation,
            destination_rows: *destination_rows_allocation,
            destination_row_count: NonZeroU32::new(2).unwrap(),
        }),
        Err(CudaKernelsError::KernelNotCompleted {
            kernel: CudaKernel::ScatterRows,
            source: CudaDriverError::ContextNotSynchronized(CudaStatus { code: 719 })
        })
    ));
}
