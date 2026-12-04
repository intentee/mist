use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::round_doubles_to_floats::RoundDoublesToFloats;

#[test]
fn doubles_round_to_their_nearest_floats() {
    let doubles = [
        1.0 + f64::powi(2.0, -24),
        3.0_f64.mul_add(f64::powi(2.0, -24), 1.0),
        -2.5,
        1e-50,
    ];
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let doubles_allocation = device.allocate_memory(doubles.len() * 8).unwrap();
    let floats_allocation = device.allocate_memory(doubles.len() * 4).unwrap();
    let mut float_bytes = vec![0_u8; doubles.len() * 4];

    device
        .copy_to_device(
            &doubles_allocation,
            0,
            &doubles
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    kernels
        .round_doubles_to_floats(RoundDoublesToFloats {
            doubles: *doubles_allocation,
            element_count: NonZeroU32::new(4).unwrap(),
            floats: *floats_allocation,
        })
        .unwrap();
    device
        .copy_from_device(&floats_allocation, 0, &mut float_bytes)
        .unwrap();
    kernels.unload().unwrap();

    assert_eq!(
        float_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect::<Vec<f32>>(),
        [1.0, 1.000_000_2, -2.5, 0.0]
    );
}
