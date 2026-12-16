use std::fmt;

use serde::Serialize;

/// Startup warning emitted when a physically feasible `--active-slots` plan falls outside the interactive SLA.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct SlaComplianceWarning {
    pub served_model_id: &'static str,
    pub active_slots: u32,
    pub max_sla_compliant_active_slots: u32,
    pub predicted_decode_millitokens_per_second_per_slot: u64,
    pub required_decode_millitokens_per_second_per_slot: u64,
    pub guaranteed_unshared_tokens_per_slot: u64,
    pub required_guaranteed_unshared_tokens_per_slot: u64,
    pub served_context_tokens: u64,
    pub required_served_context_tokens: u64,
    pub max_prompt_tokens: u64,
    pub required_max_prompt_tokens: u64,
}

impl fmt::Display for SlaComplianceWarning {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} with {} active slots is outside the interactive SLA (max SLA-compliant active slots: {}; predicted {} vs >= {} mtok/s/slot; unshared {} vs >= {} tok/slot; context {} vs >= {}; prompt {} vs >= {})",
            self.served_model_id,
            self.active_slots,
            self.max_sla_compliant_active_slots,
            self.predicted_decode_millitokens_per_second_per_slot,
            self.required_decode_millitokens_per_second_per_slot,
            self.guaranteed_unshared_tokens_per_slot,
            self.required_guaranteed_unshared_tokens_per_slot,
            self.served_context_tokens,
            self.required_served_context_tokens,
            self.max_prompt_tokens,
            self.required_max_prompt_tokens,
        )
    }
}
