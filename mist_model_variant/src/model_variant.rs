use std::fmt::Debug;

use mist_huggingface_checkpoint_pin::huggingface_checkpoint_pin::HuggingFaceCheckpointPin;
use mist_model_architecture::model_architecture::ModelArchitecture;

pub trait ModelVariant: Debug + Send + Sync {
    fn architecture(&self) -> &dyn ModelArchitecture;

    fn checkpoint_pins(&self) -> Vec<HuggingFaceCheckpointPin>;

    fn max_context_tokens(&self) -> u64;

    fn served_model_id(&self) -> &'static str;
}
