use crate::qwen_fixed_text::QwenFixedText;

/// Every constant text of Qwen's chat templates that the renderer pushes as a fixed text.
pub const QWEN_FIXED_TEXTS: [QwenFixedText; 15] = [
    QwenFixedText::AssistantRoleAndLineEnd,
    QwenFixedText::FunctionClosingTagLine,
    QwenFixedText::LineEnd,
    QwenFixedText::LineEndAndParameterClosingTagLine,
    QwenFixedText::ParagraphBreak,
    QwenFixedText::Qwen3_8LowReasoningInstructions,
    QwenFixedText::Qwen3_8XhighReasoningInstructions,
    QwenFixedText::SystemRole,
    QwenFixedText::SystemRoleAndLineEnd,
    QwenFixedText::ToolCallExample,
    QwenFixedText::ToolCallReminderClosing,
    QwenFixedText::ToolCallReminderOpening,
    QwenFixedText::ToolsEndAndCallFormat,
    QwenFixedText::ToolsHeading,
    QwenFixedText::UserRole,
];
