use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_quantization_calibration_kernels::accumulate_running_absolute_maximum_of_rows::AccumulateRunningAbsoluteMaximumOfRows;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernels::QuantizationCalibrationKernels;

#[test]
fn accumulate_running_absolute_maximum_of_rows_holding_a_non_finite_element_is_infinite() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = QuantizationCalibrationKernels::load(&device).unwrap();
    let rows: Vec<u8> = [0x3F80_u16, 0x7FC0]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let rows_allocation = device.allocate_memory(rows.len()).unwrap();
    let maximum_allocation = device.allocate_memory(4).unwrap();
    let mut maximum = [0_u8; 4];

    device.copy_to_device(&rows_allocation, 0, &rows).unwrap();
    device.zero_memory(&maximum_allocation).unwrap();
    kernels
        .accumulate_running_absolute_maximum_of_rows(
            &device,
            AccumulateRunningAbsoluteMaximumOfRows {
                rows: *rows_allocation,
                row_count: NonZeroU32::MIN,
                column_count: NonZeroU32::new(2).unwrap(),
                running_maximum: *maximum_allocation,
            },
        )
        .unwrap();
    device
        .copy_from_device(&maximum_allocation, 0, &mut maximum)
        .unwrap();
    kernels.unload(&device).unwrap();

    assert_eq!(f32::from_le_bytes(maximum), f32::INFINITY);
}
