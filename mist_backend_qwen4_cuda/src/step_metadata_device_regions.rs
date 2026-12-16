use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct StepMetadataDeviceRegions {
    pub token_ids: CudaDeviceRegion,
    pub token_slots: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub token_page_table_offsets: CudaDeviceRegion,
    pub page_tables: CudaDeviceRegion,
    pub sequence_slots: CudaDeviceRegion,
    pub sequence_token_starts: CudaDeviceRegion,
    pub prefill_sequence_token_starts: CudaDeviceRegion,
    pub sequence_token_counts: CudaDeviceRegion,
    pub sequence_past_lengths: CudaDeviceRegion,
    pub sequence_page_table_offsets: CudaDeviceRegion,
    pub conv_token_chunks: CudaDeviceRegion,
    pub delta_rule_chunks: CudaDeviceRegion,
    pub readout_row_indices: CudaDeviceRegion,
    pub selected_readout_row_indices: CudaDeviceRegion,
    pub selected_logit_union_token_ids: CudaDeviceRegion,
}
