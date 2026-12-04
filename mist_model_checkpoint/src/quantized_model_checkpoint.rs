use mist_huggingface_checkpoint_pin::checkpoint_file::CheckpointFile;
use mist_huggingface_checkpoint_pin::huggingface_checkpoint_pin::HuggingFaceCheckpointPin;
use mist_model_architecture::model_architecture::ModelArchitecture;

#[derive(Clone, Debug)]
pub struct QuantizedModelCheckpoint<'variant> {
    pub source_pins: Vec<HuggingFaceCheckpointPin>,
    pub source_architecture: &'variant dyn ModelArchitecture,
    pub records_pin: HuggingFaceCheckpointPin,
    pub files: Vec<CheckpointFile>,
}

impl QuantizedModelCheckpoint<'_> {
    #[must_use]
    pub fn pins_to_download(&self) -> Vec<HuggingFaceCheckpointPin> {
        self.source_pins
            .iter()
            .chain([&self.records_pin])
            .cloned()
            .collect()
    }
}
