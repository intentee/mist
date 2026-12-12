#[derive(Clone, Copy, Debug)]
pub struct AdmissionDemand {
    pub worst_case_tokens: u64,
    pub initial_tokens: u64,
    pub private_snapshot_kv_pages: u64,
}
