use mist_chat_prompt_qwen3_5::qwen_chat_dialect::QwenChatDialect;

use crate::model_variant::ModelVariant;

pub trait GenerationModelVariant: ModelVariant {
    fn chat_dialect(&self) -> QwenChatDialect;

    fn end_of_generation_token_texts(&self) -> &'static [&'static str];
}
