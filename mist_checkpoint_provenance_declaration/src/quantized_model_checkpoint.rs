use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_model_architecture::model_architecture::ModelArchitecture;

#[derive(Clone, Debug)]
pub struct QuantizedModelCheckpoint<'variant> {
    pub source_pins: Vec<HuggingFaceRepositoryPin>,
    pub source_architecture: &'variant dyn ModelArchitecture,
    pub records_pin: HuggingFaceRepositoryPin,
    pub files: Vec<CheckpointFile>,
}

impl QuantizedModelCheckpoint<'_> {
    #[must_use]
    pub fn pins_to_download(&self) -> Vec<HuggingFaceRepositoryPin> {
        self.source_pins
            .iter()
            .chain([&self.records_pin])
            .cloned()
            .collect()
    }
}
