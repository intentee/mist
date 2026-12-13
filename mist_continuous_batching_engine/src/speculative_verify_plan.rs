use mist_backend::speculative_verify_row::SpeculativeVerifyRow;

pub struct SpeculativeVerifyPlan {
    pub draft_token_ids: Vec<u32>,
    pub verify_rows: Vec<SpeculativeVerifyRow>,
}
