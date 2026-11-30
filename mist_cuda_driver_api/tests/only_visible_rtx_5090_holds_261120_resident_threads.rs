use mist_cuda_driver_api::cuda_device::CudaDevice;

#[test]
fn only_visible_rtx_5090_holds_261120_resident_threads() {
    assert_eq!(
        CudaDevice::open_only_visible()
            .unwrap()
            .resident_thread_capacity()
            .unwrap()
            .get(),
        170 * 1536
    );
}
