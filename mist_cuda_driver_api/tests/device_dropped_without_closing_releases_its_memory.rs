use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;

#[test]
fn device_dropped_without_closing_releases_its_memory() {
    let budget_byte_count = usize::try_from(Rtx5090.memory_budget_bytes()).unwrap();
    let device = CudaDevice::open(0).unwrap();
    let _unfreed_allocation = device.allocate_memory(budget_byte_count).unwrap();

    drop(device);

    let reopened_device = CudaDevice::open(0).unwrap();

    assert!(matches!(
        reopened_device
            .allocate_memory(budget_byte_count)
            .and_then(|allocation| reopened_device.free_memory(allocation)),
        Ok(())
    ));
}
