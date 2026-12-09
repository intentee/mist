use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernels::QuantizationCalibrationKernels;
use mist_cuda_quantization_calibration_kernels::scatter_rows::ScatterRows;

#[test]
fn scattered_rows_land_at_their_destination_row_indices() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = QuantizationCalibrationKernels::load(&device).unwrap();
    let rows: Vec<u8> = (0_u16..6).flat_map(u16::to_le_bytes).collect();
    let destination_row_indices: Vec<u8> =
        [3_u32, 0].into_iter().flat_map(u32::to_le_bytes).collect();
    let rows_allocation = device.allocate_memory(rows.len()).unwrap();
    let destination_row_indices_allocation = device
        .allocate_memory(destination_row_indices.len())
        .unwrap();
    let destination_rows_allocation = device.allocate_memory(24).unwrap();
    let mut destination_rows = [0_u8; 24];

    device.copy_to_device(&rows_allocation, 0, &rows).unwrap();
    device
        .copy_to_device(
            &destination_row_indices_allocation,
            0,
            &destination_row_indices,
        )
        .unwrap();
    device
        .copy_to_device(&destination_rows_allocation, 0, &[0xFF; 24])
        .unwrap();
    kernels
        .scatter_rows(
            &device,
            ScatterRows {
                rows: *rows_allocation,
                row_count: NonZeroU32::new(2).unwrap(),
                column_count: NonZeroU32::new(3).unwrap(),
                destination_row_indices: *destination_row_indices_allocation,
                destination_rows: *destination_rows_allocation,
                destination_row_count: NonZeroU32::new(4).unwrap(),
            },
        )
        .unwrap();
    device
        .copy_from_device(&destination_rows_allocation, 0, &mut destination_rows)
        .unwrap();
    kernels.unload(&device).unwrap();

    assert_eq!(
        destination_rows.to_vec(),
        [
            3_u16, 4, 5, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0, 1, 2
        ]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<u8>>()
    );
}
