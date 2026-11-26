pub enum DecodeAllocation {
    Decoding { token_count: usize },
    Prefilling,
}
