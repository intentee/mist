use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_cuda_kernel_families_tests::low_rank_update_case::LowRankUpdateCase;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

#[test]
fn low_rank_updated_linear_row_tiles_output_is_identical_to_each_row_projected_alone() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let output_bits_in_tiles_and_alone = |rank: u16| {
        let case = LowRankUpdateCase {
            linear_rows_case: LinearRowsCase::spanning_row_tiles(&Bf16Dtype, &Bf16Dtype).unwrap(),
            low_rank_rows: (0_u16..20 * rank)
                .map(|index| f32::from(index.wrapping_mul(389) % 409) / 200.0 - 1.0)
                .collect(),
            up_weight: (0_u32..1100 * u32::from(rank))
                .map(|index| {
                    f32::from(u16::try_from(index.wrapping_mul(431) % 433).unwrap()) / 400.0 - 0.5
                })
                .collect(),
            rank: NonZeroU32::new(u32::from(rank)).unwrap(),
            scale: 2.0,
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

        [rows_in_tiles, each_row_alone].map(|outputs| {
            outputs
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<u64>>()
        })
    };
    let rank_within_one_warp: u16 = 16;
    let rank_past_one_warp: u16 = 48;

    assert_eq!(
        [rank_within_one_warp, rank_past_one_warp]
            .map(output_bits_in_tiles_and_alone)
            .map(|[rows_in_tiles, each_row_alone]| rows_in_tiles == each_row_alone),
        [true, true]
    );
}
