use mist_tool_call::validated_tool_declarations::ValidatedToolDeclarations;
use mist_tool_call_format_qwen_xml::qwen_xml_tool_call_format::QwenXmlToolCallFormat;

pub struct DeclaredTools {
    pub validated_tool_declarations: ValidatedToolDeclarations,
    pub tool_call_format: QwenXmlToolCallFormat,
}
