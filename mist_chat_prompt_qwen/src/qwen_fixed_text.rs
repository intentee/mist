/// Constant texts of Qwen4's official `chat_template.jinja`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QwenFixedText {
    AssistantRoleAndLineEnd,
    FunctionClosingTagLine,
    LineEnd,
    LineEndAndParameterClosingTagLine,
    ParagraphBreak,
    SystemEffortHighHeader,
    SystemEffortLowHeader,
    SystemEffortMediumHeader,
    SystemEffortOffHeader,
    SystemEffortXhighHeader,
    SystemRoleAndLineEnd,
    ToolCallExample,
    ToolRoleAndLineEnd,
    ToolsEndAndCallFormat,
    ToolsHeading,
    UserRoleAndLineEnd,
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
            Self::SystemEffortHighHeader => "system\nReasoning effort is set to high.",
            Self::SystemEffortLowHeader => "system\nReasoning effort is set to low.",
            Self::SystemEffortMediumHeader => "system\nReasoning effort is set to medium.",
            Self::SystemEffortOffHeader => "system\nReasoning effort is set to off.",
            Self::SystemEffortXhighHeader => "system\nReasoning effort is set to xhigh.",
            Self::SystemRoleAndLineEnd => "system\n",
            Self::ToolCallExample => {
                "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"
            }
            Self::ToolRoleAndLineEnd => "tool\n",
            Self::ToolsEndAndCallFormat => {
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            }
            Self::ToolsHeading => {
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            }
            Self::UserRoleAndLineEnd => "user\n",
        }
    }
}
