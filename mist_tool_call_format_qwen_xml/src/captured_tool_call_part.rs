use mist_tool_call::validated_tool::ValidatedTool;

use crate::parameter_value_kind::ParameterValueKind;

#[derive(Clone, Debug)]
pub enum CapturedToolCallPart {
    Function {
        tool: ValidatedTool,
    },
    ParameterValue {
        parameter_name: String,
        value_kind: ParameterValueKind,
    },
}
