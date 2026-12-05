use std::error::Error;

use mist_tool_call::tool_declaration::ToolDeclaration;

use crate::chat_message::ChatMessage;
use crate::chat_prompt::ChatPrompt;
use crate::thinking_mode::ThinkingMode;

pub trait ChatPromptRenderer {
    type Error: Error;

    fn fixed_texts(&self) -> Vec<&'static str>;

    /// # Errors
    ///
    /// Returns the renderer's error for a conversation that has no well-formed rendering.
    fn render_with_generation_prompt(
        &self,
        messages: &[ChatMessage],
        tool_declarations: &[ToolDeclaration],
        thinking_mode: ThinkingMode,
    ) -> Result<ChatPrompt, Self::Error>;
}
