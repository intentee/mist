#[derive(Clone, Copy, Debug)]
pub struct AdmissionDemand {
    pub worst_case_token_count: u64,
    pub private_snapshot_kv_page_count: u64,
}
