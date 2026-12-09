use mist_qwen_chat_template_variant::qwen_chat_dialect::QwenChatDialect;

use crate::end_of_generation_token_texts::EndOfGenerationTokenTexts;
use crate::model_variant::ModelVariant;

pub trait GenerationModelVariant: ModelVariant {
    fn chat_dialect(&self) -> QwenChatDialect;

    fn end_of_generation_token_texts(&self) -> EndOfGenerationTokenTexts;
}
