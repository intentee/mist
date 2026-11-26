use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;

#[test]
fn device_budget_is_allocated_and_freed() {
    let device = CudaDevice::open(0).unwrap();
    let allocation = device
        .allocate_memory(usize::try_from(Rtx5090.memory_budget_bytes()).unwrap())
        .unwrap();

    assert!(matches!(
        device.free_memory(allocation).and_then(|()| device.close()),
        Ok(())
    ));
}
