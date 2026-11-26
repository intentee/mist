use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaStepMetadataRegions {
    pub token_ids: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub token_key_value_slots: CudaDeviceRegion,
    pub token_page_table_offsets: CudaDeviceRegion,
    pub readout_row_indices: CudaDeviceRegion,
    pub page_table: CudaDeviceRegion,
    pub sequence_token_starts: CudaDeviceRegion,
    pub sequence_token_counts: CudaDeviceRegion,
    pub sequence_state_slots: CudaDeviceRegion,
}
