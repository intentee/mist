use mist_cuda_driver_api::cuda_compute_capability::CudaComputeCapability;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_properties::CudaDeviceProperties;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;

#[test]
fn only_visible_rtx_5090_reports_its_name_and_compute_capability() {
    assert!(matches!(
        CudaDevice::open_only_visible().unwrap().properties().unwrap(),
        CudaDeviceProperties {
            name,
            compute_capability: CudaComputeCapability { major: 12, minor: 0 },
            multiprocessor_count,
            memory_bandwidth_bytes_per_second,
            l2_cache_bytes,
            ..
        } if name == Rtx5090.device_name()
            && multiprocessor_count.get() == 170
            && memory_bandwidth_bytes_per_second.get() >= 1_000_000_000_000
            && l2_cache_bytes >= 32 * 1024 * 1024
    ));
}
