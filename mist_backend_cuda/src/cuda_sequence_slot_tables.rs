use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaSequenceSlotTables {
    pub kv_page_table_region: CudaDeviceRegion,
    pub kv_page_table_offset: u32,
    pub recurrent_state_fragment_addresses: CudaDeviceRegion,
}
