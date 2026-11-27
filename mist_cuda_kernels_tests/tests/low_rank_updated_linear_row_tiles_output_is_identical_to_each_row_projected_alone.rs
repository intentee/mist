use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernels_tests::linear_rows_case::LinearRowsCase;
use mist_cuda_kernels_tests::low_rank_update_case::LowRankUpdateCase;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

#[test]
fn low_rank_updated_linear_row_tiles_output_is_identical_to_each_row_projected_alone() {
    let rank: u16 = 16;
    let case = LowRankUpdateCase {
        linear_rows_case: LinearRowsCase::spanning_row_tiles(&Bf16Dtype, &Bf16Dtype).unwrap(),
        low_rank_rows: (0_u16..20 * rank)
            .map(|index| f32::from(index.wrapping_mul(389) % 409) / 200.0 - 1.0)
            .collect(),
        up_weight: (0_u16..1100 * rank)
            .map(|index| f32::from(index.wrapping_mul(431) % 433) / 400.0 - 0.5)
            .collect(),
        rank: NonZeroU32::new(u32::from(rank)).unwrap(),
        scale: 2.0,
    };
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let rows_in_tiles = case
        .kernel_output_rows(case_device_memory, &kernels)
        .unwrap();
    let each_row_alone = case
        .each_row_alone()
        .unwrap()
        .iter()
        .flat_map(|row_case| {
            row_case
                .kernel_output_rows(case_device_memory, &kernels)
                .unwrap()
        })
        .collect::<Vec<f64>>();

    assert_eq!(
        rows_in_tiles
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>(),
        each_row_alone
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>()
    );
}
