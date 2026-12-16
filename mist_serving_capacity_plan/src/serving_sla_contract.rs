/// Target interactive serving throughput and context bounds evaluated at startup.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ServingSlaContract {
    pub min_decode_millitokens_per_second_per_slot: u64,
    pub min_served_context_tokens: u64,
    pub target_served_context_tokens: u64,
    pub required_max_prompt_tokens: u64,
    pub min_guaranteed_unshared_tokens_per_slot: u64,
}

impl ServingSlaContract {
    /// Default interactive agent contract: `>= 100 tok/s/slot`, `32k..64k` context, `>= 16k` prompt, `>= 8k` unshared/slot.
    #[must_use]
    pub const fn qwen4_interactive() -> Self {
        Self {
            min_decode_millitokens_per_second_per_slot: 100_000,
            min_served_context_tokens: 32_768,
            target_served_context_tokens: 65_536,
            required_max_prompt_tokens: 16_384,
            min_guaranteed_unshared_tokens_per_slot: 8_192,
        }
    }
}
