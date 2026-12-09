use mist_huggingface_pinned_repository::checkpoint_file::CheckpointFile;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;

use crate::quantized_model_checkpoint::QuantizedModelCheckpoint;

#[derive(Clone, Debug)]
pub enum ModelCheckpoint<'variant> {
    Published(Vec<HuggingFaceRepositoryPin>),
    Quantized(QuantizedModelCheckpoint<'variant>),
}

impl ModelCheckpoint<'_> {
    #[must_use]
    pub fn files(&self) -> Vec<CheckpointFile> {
        match self {
            Self::Published(pins) => pins
                .iter()
                .flat_map(|HuggingFaceRepositoryPin { files, .. }| files)
                .copied()
                .collect(),
            Self::Quantized(QuantizedModelCheckpoint { files, .. }) => files.clone(),
        }
    }

    #[must_use]
    pub fn pins_to_download(&self) -> Vec<HuggingFaceRepositoryPin> {
        match self {
            Self::Published(pins) => pins.clone(),
            Self::Quantized(quantized) => quantized.pins_to_download(),
        }
    }
}
