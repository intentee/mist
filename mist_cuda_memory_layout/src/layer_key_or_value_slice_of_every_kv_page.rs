use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LayerKeyOrValueSliceOfEveryKvPage {
    pub pool_starting_at_slice_of_page_zero: CudaDeviceRegion,
    pub slice_byte_count: usize,
}
