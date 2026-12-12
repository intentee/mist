use std::collections::BTreeMap;

use serde_json::Value;

use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_token_constraint::grammar_capture::GrammarCapture;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_tool_call::generated_tool_call::GeneratedToolCall;
use mist_tool_call::tool_parameter::ToolParameter;
use mist_tool_call::validated_tool::ValidatedTool;
use mist_tool_call::validated_tool_declarations::ValidatedToolDeclarations;

use crate::captured_tool_call_part::CapturedToolCallPart;
use crate::parameter_value_kind::ParameterValueKind;
use crate::parsed_tool_calls::ParsedToolCalls;
use crate::qwen_xml_tool_call_error::QwenXmlToolCallError;
use crate::tool_call_format_options::ToolCallFormatOptions;

#[derive(Clone, Debug)]
pub struct QwenXmlToolCallFormat {
    pub output_grammar: OutputGrammar,
    captured_parts: BTreeMap<String, CapturedToolCallPart>,
}

impl QwenXmlToolCallFormat {
    #[must_use]
    pub fn new(
        validated_tool_declarations: &ValidatedToolDeclarations,
        thinking_mode: ThinkingMode,
        ToolCallFormatOptions { required, parallel }: ToolCallFormatOptions,
    ) -> Self {
        let mut captured_parts = BTreeMap::new();
        let tool_calls_clause = if required {
            "tool_calls"
        } else {
            "tool_calls?"
        };
        let tool_calls_rule = if parallel {
            "tool_calls: tool_call (\"\\n\" tool_call)*"
        } else {
            "tool_calls: tool_call"
        };
        let mut rules = vec![
            match thinking_mode {
                ThinkingMode::Disabled => format!("start: CONTENT? {tool_calls_clause}"),
                ThinkingMode::Enabled(_) => {
                    format!("start: REASONING? </think> CONTENT? {tool_calls_clause}")
                }
            },
            "REASONING: /(.|\\n)+/".to_owned(),
            "CONTENT: /(.|\\n)+/".to_owned(),
            tool_calls_rule.to_owned(),
        ];
        let mut function_names = Vec::new();

        for (tool_index, tool) in validated_tool_declarations.tools().iter().enumerate() {
            let ValidatedTool {
                declaration,
                parameters,
                ..
            } = tool;
            let function_rule_name = format!("f{tool_index}");
            let mut function_items =
                vec![Self::literal(&format!("<function={}>\n", declaration.name))];

            for (
                parameter_index,
                ToolParameter {
                    name,
                    schema,
                    declared_type,
                    required,
                },
            ) in parameters.iter().enumerate()
            {
                let value_rule_name = format!("f{tool_index}p{parameter_index}");
                let parameter_rule_name = format!("{value_rule_name}_parameter");
                let value_kind = ParameterValueKind::of_declared_type(*declared_type);

                rules.push(match value_kind {
                    ParameterValueKind::Json => format!(
                        "{parameter_rule_name}: {} {value_rule_name} \"\\n</parameter>\\n\"",
                        Self::literal(&format!("<parameter={name}>\n"))
                    ),
                    ParameterValueKind::Text => format!(
                        "{parameter_rule_name}: {} {value_rule_name}",
                        Self::literal(&format!("<parameter={name}>\n"))
                    ),
                });
                rules.push(match value_kind {
                    ParameterValueKind::Json => {
                        format!("{value_rule_name}[capture]: %json {schema}")
                    }
                    ParameterValueKind::Text => format!(
                        "{value_rule_name}[capture, stop={}]: /(.|\\n)*/",
                        Self::literal("\n</parameter>\n")
                    ),
                });
                function_items.push(if *required {
                    parameter_rule_name
                } else {
                    format!("{parameter_rule_name}?")
                });
                captured_parts.insert(
                    value_rule_name,
                    CapturedToolCallPart::ParameterValue {
                        parameter_name: name.clone(),
                        value_kind,
                    },
                );
            }

            function_items.push("\"</function>\\n\"".to_owned());
            rules.push(format!(
                "{function_rule_name}[capture]: {}",
                function_items.join(" ")
            ));
            captured_parts.insert(
                function_rule_name.clone(),
                CapturedToolCallPart::Function { tool: tool.clone() },
            );
            function_names.push(function_rule_name);
        }

        rules.push(format!(
            "tool_call: <tool_call> \"\\n\" ({}) </tool_call>",
            function_names.join(" | ")
        ));

        Self {
            output_grammar: OutputGrammar::Lark {
                source: rules.join("\n"),
            },
            captured_parts,
        }
    }

    /// # Errors
    ///
    /// Returns the [`QwenXmlToolCallError`] of captures that are not this grammar's, or of parameter values that cannot be read.
    pub fn tool_calls(
        &self,
        grammar_captures: &[GrammarCapture],
    ) -> Result<Vec<GeneratedToolCall<'_>>, QwenXmlToolCallError> {
        grammar_captures
            .iter()
            .try_fold(
                ParsedToolCalls::default(),
                |parsed_tool_calls, GrammarCapture { name, value }| {
                    self.captured_parts
                        .get(name)
                        .ok_or_else(|| QwenXmlToolCallError::UnknownCaptureName {
                            name: name.clone(),
                        })
                        .and_then(|captured_tool_call_part| {
                            parsed_tool_calls.with_capture(captured_tool_call_part, value)
                        })
                },
            )
            .map(|ParsedToolCalls { tool_calls, .. }| tool_calls)
    }

    fn literal(text: &str) -> String {
        Value::String(text.to_owned()).to_string()
    }
}

#[cfg(test)]
mod tests {
    use std::iter;

    use serde_json::json;

    use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
    use mist_chat_prompt::thinking_mode::ThinkingMode;
    use mist_token_constraint::grammar_capture::GrammarCapture;
    use mist_token_constraint::token_constraint::TokenConstraint;
    use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
    use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
    use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
    use mist_token_constraint_llguidance_tests::byte_level_special_token::ByteLevelSpecialToken;
    use mist_token_constraint_llguidance_tests::byte_level_vocabulary_factory::byte_level_vocabulary_factory;
    use mist_tool_call::generated_tool_call::GeneratedToolCall;
    use mist_tool_call::tool_call::ToolCall;
    use mist_tool_call::tool_declaration::ToolDeclaration;
    use mist_tool_call::tool_error::ToolError;
    use mist_tool_call::validated_tool_declarations::ValidatedToolDeclarations;

    use super::QwenXmlToolCallFormat;
    use crate::qwen_xml_tool_call_error::QwenXmlToolCallError;
    use crate::tool_call_format_options::ToolCallFormatOptions;

    fn weather_grammar(thinking_mode: ThinkingMode) -> QwenXmlToolCallFormat {
        QwenXmlToolCallFormat::new(
            &ValidatedToolDeclarations::new(vec![ToolDeclaration {
                name: "get_weather".to_owned(),
                description: None,
                parameters_schema: json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    "required": ["city"]
                }),
            }])
            .unwrap(),
            thinking_mode,
            ToolCallFormatOptions {
                required: false,
                parallel: true,
            },
        )
    }

    fn text_token_ids(text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    fn constraint_after(
        QwenXmlToolCallFormat { output_grammar, .. }: &QwenXmlToolCallFormat,
        token_ids: &[u32],
    ) -> Result<LlguidanceTokenConstraint, LlguidanceTokenConstraintError> {
        let mut constraint = byte_level_vocabulary_factory()
            .unwrap()
            .compile(output_grammar)
            .unwrap();

        token_ids
            .iter()
            .try_for_each(|token_id| constraint.consume_token_id(*token_id))
            .map(|()| constraint)
    }

    fn tool_call_token_ids(function_text: &str) -> Vec<u32> {
        iter::once(ByteLevelSpecialToken::ToolCallStart.token_id())
            .chain(text_token_ids(function_text))
            .chain([ByteLevelSpecialToken::ToolCallEnd.token_id()])
            .collect()
    }

    #[test]
    fn tool_call_is_parsed_from_the_captures_of_its_grammar() {
        let grammar = weather_grammar(ThinkingMode::Disabled);
        let token_ids: Vec<u32> = text_token_ids("ok\n\n")
            .into_iter()
            .chain(tool_call_token_ids(
                "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n",
            ))
            .collect();

        assert_eq!(
            grammar
                .tool_calls(
                    &constraint_after(&grammar, &token_ids)
                        .unwrap()
                        .captures_after(0)
                )
                .unwrap()
                .into_iter()
                .map(GeneratedToolCall::validate)
                .collect::<Result<Vec<ToolCall>, ToolError>>()
                .unwrap(),
            [ToolCall {
                name: "get_weather".to_owned(),
                arguments: json!({"city": "Paris", "days": 3})
                    .as_object()
                    .cloned()
                    .unwrap(),
            }]
        );
    }

    #[test]
    fn reasoning_precedes_tool_calls_that_omit_optional_parameters() {
        let grammar = weather_grammar(ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested));
        let token_ids: Vec<u32> = text_token_ids("hmm")
            .into_iter()
            .chain([ByteLevelSpecialToken::ThinkEnd.token_id()])
            .chain(tool_call_token_ids(
                "\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n",
            ))
            .collect();

        assert_eq!(
            grammar
                .tool_calls(
                    &constraint_after(&grammar, &token_ids)
                        .unwrap()
                        .captures_after(0)
                )
                .unwrap()
                .into_iter()
                .map(GeneratedToolCall::validate)
                .collect::<Result<Vec<ToolCall>, ToolError>>()
                .unwrap(),
            [ToolCall {
                name: "get_weather".to_owned(),
                arguments: json!({"city": "Rome"}).as_object().cloned().unwrap(),
            }]
        );
    }

    #[test]
    fn capture_that_is_not_part_of_the_grammar_is_rejected() {
        assert!(matches!(
            weather_grammar(ThinkingMode::Disabled).tool_calls(&[GrammarCapture {
                name: "f9".to_owned(),
                value: Vec::new(),
            }]),
            Err(QwenXmlToolCallError::UnknownCaptureName { name }) if name == "f9"
        ));
    }

    #[test]
    fn call_of_an_undeclared_function_is_rejected_by_the_grammar() {
        let grammar = weather_grammar(ThinkingMode::Disabled);

        assert!(matches!(
            constraint_after(&grammar, &tool_call_token_ids("\n<function=get_time>\n")),
            Err(LlguidanceTokenConstraintError::TokenIdRejected { token_id: 116, .. })
        ));
    }
}
