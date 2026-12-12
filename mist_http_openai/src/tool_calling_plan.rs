use mist_tool_call::tool_declaration::ToolDeclaration;

use crate::tool_calling::ToolCalling;

pub struct ToolCallingPlan {
    pub tool_calling: ToolCalling,
    pub prompt_tool_declarations: Vec<ToolDeclaration>,
}
