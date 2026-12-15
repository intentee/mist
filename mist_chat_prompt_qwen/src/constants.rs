use crate::qwen_fixed_text::QwenFixedText;

/// Every constant text of Qwen4's chat template that the renderer pushes as a fixed text.
pub const QWEN_FIXED_TEXTS: [QwenFixedText; 15] = [
    QwenFixedText::AssistantRoleAndLineEnd,
    QwenFixedText::FunctionClosingTagLine,
    QwenFixedText::LineEnd,
    QwenFixedText::LineEndAndParameterClosingTagLine,
    QwenFixedText::ParagraphBreak,
    QwenFixedText::SystemEffortHighHeader,
    QwenFixedText::SystemEffortLowHeader,
    QwenFixedText::SystemEffortOffHeader,
    QwenFixedText::SystemEffortXhighHeader,
    QwenFixedText::SystemRoleAndLineEnd,
    QwenFixedText::ToolCallExample,
    QwenFixedText::ToolRoleAndLineEnd,
    QwenFixedText::ToolsEndAndCallFormat,
    QwenFixedText::ToolsHeading,
    QwenFixedText::UserRoleAndLineEnd,
];
