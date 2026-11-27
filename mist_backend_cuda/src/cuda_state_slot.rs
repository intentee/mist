use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaStateSlot {
    pub recurrent_state_fragments: Vec<CudaDeviceRegion>,
    pub kv_page_table_region: CudaDeviceRegion,
    pub kv_page_table_offset: u32,
}
