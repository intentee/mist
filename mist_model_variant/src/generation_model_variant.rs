use mist_chat_prompt_qwen3_5::qwen3_5_chat_dialect::Qwen3_5ChatDialect;

use crate::model_variant::ModelVariant;

pub trait GenerationModelVariant: ModelVariant {
    fn chat_dialect(&self) -> Qwen3_5ChatDialect;

    fn end_of_generation_token_texts(&self) -> &'static [&'static str];
}
