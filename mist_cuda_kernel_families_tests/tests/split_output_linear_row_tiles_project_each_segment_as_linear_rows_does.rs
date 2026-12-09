use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::output_segment_column_counts::OutputSegmentColumnCounts;
use mist_cuda_kernel_families_tests::split_output_linear_rows_case::SplitOutputLinearRowsCase;

#[test]
fn split_output_linear_row_tiles_project_each_segment_as_linear_rows_does() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };

    for row_count in [20, 70] {
        let case = SplitOutputLinearRowsCase::seeded(
            NonZeroU32::new(row_count).unwrap(),
            OutputSegmentColumnCounts {
                column_counts: [336, 176, 16, 16]
                    .map(|width| NonZeroU32::new(width).unwrap())
                    .to_vec(),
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
