use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;

#[must_use]
pub fn tiny_byte_level_end_of_generation_token_ids() -> EndOfGenerationTokenIds {
    EndOfGenerationTokenIds::new(257, [264])
}
