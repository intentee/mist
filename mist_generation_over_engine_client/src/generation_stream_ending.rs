use mist_continuous_batching_engine::generation_ending::GenerationEnding;

#[derive(Clone, Debug, PartialEq)]
pub struct GenerationStreamEnding {
    pub ending: GenerationEnding,
    pub trailing_text: Option<String>,
}
