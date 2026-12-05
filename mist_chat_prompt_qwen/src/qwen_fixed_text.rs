/// The constant texts of Qwen's chat templates, verbatim from `chat_template.jinja` of `Qwen/Qwen3.5-0.8B` at `2fc06364` and `RedHatAI/Qwen3.8-27B-NVFP4` at `5dd2bd1f`; the reasoning instructions only from the latter, its lines 52 and 54.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QwenFixedText {
    AssistantRoleAndLineEnd,
    FunctionClosingTagLine,
    LineEnd,
    LineEndAndParameterClosingTagLine,
    ParagraphBreak,
    Qwen3_8LowReasoningInstructions,
    Qwen3_8XhighReasoningInstructions,
    SystemRole,
    SystemRoleAndLineEnd,
    ToolCallExample,
    ToolCallReminderClosing,
    ToolCallReminderOpening,
    ToolsEndAndCallFormat,
    ToolsHeading,
    UserRole,
}

impl QwenFixedText {
    #[must_use]
    pub const fn text(self) -> &'static str {
        match self {
            Self::AssistantRoleAndLineEnd => "assistant\n",
            Self::FunctionClosingTagLine => "</function>\n",
            Self::LineEnd => "\n",
            Self::LineEndAndParameterClosingTagLine => "\n</parameter>\n",
            Self::ParagraphBreak => "\n\n",
            Self::Qwen3_8LowReasoningInstructions => {
                "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
            }
            Self::Qwen3_8XhighReasoningInstructions => {
                "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
            }
            Self::SystemRole => "system",
            Self::SystemRoleAndLineEnd => "system\n",
            Self::ToolCallExample => {
                "\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n"
            }
            Self::ToolCallReminderClosing => {
                " XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"
            }
            Self::ToolCallReminderOpening => {
                "\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within "
            }
            Self::ToolsEndAndCallFormat => {
                "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            }
            Self::ToolsHeading => {
                "# Tools\n\nYou have access to the following functions:\n\n<tools>"
            }
            Self::UserRole => "user",
        }
    }
}
