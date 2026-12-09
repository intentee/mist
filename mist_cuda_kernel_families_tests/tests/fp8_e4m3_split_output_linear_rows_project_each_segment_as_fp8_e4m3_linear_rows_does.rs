use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::fp8_e4m3_split_output_linear_rows_case::Fp8E4m3SplitOutputLinearRowsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::output_segment_column_counts::OutputSegmentColumnCounts;

#[test]
fn fp8_e4m3_split_output_linear_rows_project_each_segment_as_fp8_e4m3_linear_rows_does() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };

    for column_counts in [vec![336, 208], vec![336, 176, 16, 16]] {
        for row_count in [5, 40, 150] {
            let case = Fp8E4m3SplitOutputLinearRowsCase::seeded(
                NonZeroU32::new(row_count).unwrap(),
                NonZeroU32::new(1520).unwrap(),
                OutputSegmentColumnCounts {
                    column_counts: column_counts
                        .iter()
                        .map(|&width| NonZeroU32::new(width).unwrap())
                        .collect(),
                },
            )
            .unwrap();

            assert_eq!(
                case.split_output_rows(case_device_memory, &kernels)
                    .unwrap()
                    .iter()
                    .map(|segment| segment.iter().map(|value| value.to_bits()).collect())
                    .collect::<Vec<Vec<u64>>>(),
                case.each_segment_alone_output_rows(case_device_memory, &kernels)
                    .unwrap()
                    .iter()
                    .map(|segment| segment.iter().map(|value| value.to_bits()).collect())
                    .collect::<Vec<Vec<u64>>>()
            );
        }
    }
}
