use std::collections::BTreeSet;

use serde_json::Value;

use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;

use crate::tool_declaration::ToolDeclaration;
use crate::tool_error::ToolError;
use crate::tool_parameter::ToolParameter;
use crate::validated_tool::ValidatedTool;

#[derive(Clone, Debug)]
pub struct ValidatedToolDeclarations {
    tools: Vec<ValidatedTool>,
}

impl ValidatedToolDeclarations {
    /// # Errors
    ///
    /// Returns the [`ToolError`] of a tool declared twice, with a name the call format cannot carry, or with parameters that are not a compilable object schema.
    pub fn new(declarations: Vec<ToolDeclaration>) -> Result<Self, ToolError> {
        if declarations.is_empty() {
            return Err(ToolError::ToolDeclarationsEmpty);
        }

        let mut declared_names = BTreeSet::new();

        declarations
            .into_iter()
            .map(|declaration| {
                if declared_names.insert(declaration.name.clone()) {
                    Self::validated_tool(declaration)
                } else {
                    Err(ToolError::DuplicateToolName {
                        name: declaration.name,
                    })
                }
            })
            .collect::<Result<Vec<ValidatedTool>, ToolError>>()
            .map(|tools| Self { tools })
    }

    #[must_use]
    pub fn tools(&self) -> &[ValidatedTool] {
        &self.tools
    }

    fn validated_tool(declaration: ToolDeclaration) -> Result<ValidatedTool, ToolError> {
        let name_is_allowed = (1..=64).contains(&declaration.name.len())
            && declaration.name.chars().all(|character| {
                character.is_ascii_alphanumeric() || character == '_' || character == '-'
            });

        if !name_is_allowed {
            return Err(ToolError::ToolNameMalformed {
                name: declaration.name,
            });
        }

        let required_names: BTreeSet<&str> = declaration
            .parameters_schema
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let is_object_schema = declaration
            .parameters_schema
            .get("type")
            .and_then(Value::as_str)
            == Some("object");
        let Some(properties) = declaration
            .parameters_schema
            .get("properties")
            .and_then(Value::as_object)
            .filter(|_properties| is_object_schema)
        else {
            return Err(ToolError::ToolParametersNotAnObjectSchema {
                name: declaration.name,
            });
        };
        let parameters: Vec<ToolParameter> = properties
            .iter()
            .map(|(parameter_name, schema)| ToolParameter {
                name: parameter_name.clone(),
                schema: schema.clone(),
                required: required_names.contains(parameter_name.as_str()),
            })
            .collect();

        JsonSchemaOutputValidator::new(&declaration.parameters_schema)
            .map_err(|source| ToolError::ToolParametersNotCompilable {
                name: declaration.name.clone(),
                source,
            })
            .map(|arguments_validator| ValidatedTool {
                declaration,
                parameters,
                arguments_validator,
            })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;
    use serde_json::json;

    use super::ValidatedToolDeclarations;
    use crate::generated_tool_call::GeneratedToolCall;
    use crate::tool_call::ToolCall;
    use crate::tool_declaration::ToolDeclaration;
    use crate::tool_error::ToolError;
    use crate::tool_parameter::ToolParameter;

    fn declaration(name: &str, parameters_schema: Value) -> ToolDeclaration {
        ToolDeclaration {
            name: name.to_owned(),
            description: None,
            parameters_schema,
        }
    }

    fn weather_declarations() -> ValidatedToolDeclarations {
        ValidatedToolDeclarations::new(vec![declaration(
            "get_weather",
            json!({
                "type": "object",
                "properties": {"days": {"type": "integer"}, "city": {"type": "string"}},
                "required": ["city"]
            }),
        )])
        .unwrap()
    }

    fn arguments(arguments: &Value) -> serde_json::Map<String, Value> {
        arguments.as_object().cloned().unwrap()
    }

    #[test]
    fn parameters_keep_their_declaration_order_schema_and_requirement() {
        assert_eq!(
            weather_declarations()
                .tools()
                .first()
                .map(|tool| tool.parameters.clone()),
            Some(vec![
                ToolParameter {
                    name: "days".to_owned(),
                    schema: json!({"type": "integer"}),
                    required: false,
                },
                ToolParameter {
                    name: "city".to_owned(),
                    schema: json!({"type": "string"}),
                    required: true,
                },
            ])
        );
    }

    #[test]
    fn empty_tool_list_is_rejected() {
        assert!(matches!(
            ValidatedToolDeclarations::new(Vec::new()),
            Err(ToolError::ToolDeclarationsEmpty)
        ));
    }

    #[test]
    fn tool_declared_twice_is_rejected() {
        assert!(matches!(
            ValidatedToolDeclarations::new(vec![
                declaration("a", json!({"type": "object", "properties": {}})),
                declaration("a", json!({"type": "object", "properties": {}})),
            ]),
            Err(ToolError::DuplicateToolName { name }) if name == "a"
        ));
    }

    #[test]
    fn tool_name_outside_the_allowed_characters_is_rejected() {
        assert!(matches!(
            ValidatedToolDeclarations::new(vec![declaration(
                "get weather",
                json!({"type": "object", "properties": {}})
            )]),
            Err(ToolError::ToolNameMalformed { .. })
        ));
    }

    #[test]
    fn parameters_that_are_not_an_object_schema_are_rejected() {
        assert!(matches!(
            ValidatedToolDeclarations::new(vec![declaration("a", json!({"type": "string"}))]),
            Err(ToolError::ToolParametersNotAnObjectSchema { .. })
        ));
    }

    #[test]
    fn parameters_schema_that_does_not_compile_is_rejected() {
        assert!(matches!(
            ValidatedToolDeclarations::new(vec![declaration(
                "a",
                json!({"type": "object", "properties": {"b": {"type": 5}}})
            )]),
            Err(ToolError::ToolParametersNotCompilable { .. })
        ));
    }

    #[test]
    fn call_whose_arguments_the_schema_accepts_is_valid() {
        let declarations = weather_declarations();

        assert_eq!(
            GeneratedToolCall {
                tool: declarations.tools().first().unwrap(),
                arguments: arguments(&json!({"city": "Paris"})),
            }
            .validated()
            .unwrap(),
            ToolCall {
                name: "get_weather".to_owned(),
                arguments: arguments(&json!({"city": "Paris"})),
            }
        );
    }

    #[test]
    fn call_whose_arguments_violate_the_schema_is_rejected() {
        let declarations = weather_declarations();

        assert!(matches!(
            GeneratedToolCall {
                tool: declarations.tools().first().unwrap(),
                arguments: arguments(&json!({"days": 3})),
            }
            .validated(),
            Err(ToolError::ToolCallArgumentsViolateSchema { .. })
        ));
    }
}
