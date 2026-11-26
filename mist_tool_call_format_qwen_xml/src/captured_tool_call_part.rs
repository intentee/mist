use crate::parameter_value_kind::ParameterValueKind;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CapturedToolCallPart {
    Function {
        tool_name: String,
    },
    ParameterValue {
        parameter_name: String,
        value_kind: ParameterValueKind,
    },
}
