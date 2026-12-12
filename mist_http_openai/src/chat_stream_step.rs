use crate::openai_chat_chunk_choice::OpenAiChatChunkChoice;

pub enum ChatStreamStep {
    Emit(OpenAiChatChunkChoice),
    Skip,
    Stop { prefix_before_stop: String },
}
