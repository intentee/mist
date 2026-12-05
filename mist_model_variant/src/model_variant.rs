use std::fmt::Debug;

use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_checkpoint::model_checkpoint::ModelCheckpoint;

pub trait ModelVariant: Debug + Send + Sync {
    fn architecture(&self) -> &dyn ModelArchitecture;

    fn checkpoint(&self) -> ModelCheckpoint<'_>;

    fn max_context_tokens(&self) -> u64;

    fn served_model_id(&self) -> &'static str;

    /// The text of a token the model's pinned tokenizer declares, which the engine warms up on before it reports ready.
    fn warmup_token_text(&self) -> &'static str;
}
