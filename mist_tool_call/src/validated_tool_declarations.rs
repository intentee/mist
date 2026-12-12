use std::collections::BTreeSet;

use serde::Deserialize;
use serde_json::Value;

use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;

use crate::constants::TOOL_NAME_MAX_LENGTH;
use crate::tool_declaration::ToolDeclaration;
use crate::tool_error::ToolError;
use crate::tool_parameter::ToolParameter;
use crate::tool_parameter_type::ToolParameterType;
use crate::tool_parameters_schema::ToolParametersSchema;
use crate::tool_parameters_schema_type::ToolParametersSchemaType;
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

    fn declared_parameter_type(
        name: &str,
        parameter_name: &str,
        schema: &Value,
    ) -> Result<ToolParameterType, ToolError> {
        schema
            .get("type")
            .ok_or_else(|| ToolError::ToolParameterTypeMissing {
                name: name.to_owned(),
                parameter_name: parameter_name.to_owned(),
            })
            .and_then(|declared_type| {
                ToolParameterType::deserialize(declared_type).map_err(|source| {
                    ToolError::ToolParameterTypeNotOneJsonType {
                        name: name.to_owned(),
                        parameter_name: parameter_name.to_owned(),
                        source,
                    }
                })
            })
    }

    fn is_valid_identifier(identifier: &str) -> bool {
        (1..=TOOL_NAME_MAX_LENGTH).contains(&identifier.len())
            && identifier.chars().all(|character| {
                character.is_ascii_alphanumeric() || character == '_' || character == '-'
            })
    }

    fn validated_tool(declaration: ToolDeclaration) -> Result<ValidatedTool, ToolError> {
        if !Self::is_valid_identifier(&declaration.name) {
            return Err(ToolError::ToolNameMalformed {
                name: declaration.name,
            });
        }

        let arguments_validator = JsonSchemaOutputValidator::new(&declaration.parameters_schema)
            .map_err(|source| ToolError::ToolParametersNotCompilable {
                name: declaration.name.clone(),
                source,
            })?;
        let ToolParametersSchema {
            schema_type: ToolParametersSchemaType::Object,
            properties,
            required,
        } = ToolParametersSchema::deserialize(&declaration.parameters_schema).map_err(
            |source| ToolError::ToolParametersNotAnObjectSchema {
                name: declaration.name.clone(),
                source,
            },
        )?;

        if let Some(parameter_name) = required
            .iter()
            .find(|parameter_name| !properties.contains_key(*parameter_name))
        {
            return Err(ToolError::RequiredParameterWithoutProperty {
                name: declaration.name,
                parameter_name: parameter_name.clone(),
            });
        }

        properties
            .into_iter()
            .map(|(parameter_name, schema)| {
                if !Self::is_valid_identifier(&parameter_name) {
                    return Err(ToolError::ToolParameterNameMalformed {
                        name: declaration.name.clone(),
                        parameter_name,
                    });
                }

                Self::declared_parameter_type(&declaration.name, &parameter_name, &schema).map(
                    |declared_type| ToolParameter {
                        required: required.contains(&parameter_name),
                        name: parameter_name,
                        schema,
                        declared_type,
                    },
                )
            })
            .collect::<Result<Vec<ToolParameter>, ToolError>>()
            .map(|parameters| ValidatedTool {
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
    use crate::tool_parameter_type::ToolParameterType;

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
                    declared_type: ToolParameterType::Integer,
                    required: false,
                },
                ToolParameter {
                    name: "city".to_owned(),
                    schema: json!({"type": "string"}),
                    declared_type: ToolParameterType::String,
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
    fn parameter_name_outside_the_allowed_characters_is_rejected() {
        assert!(matches!(
            ValidatedToolDeclarations::new(vec![declaration(
                "demo",
                json!({
                    "type": "object",
                    "properties": {"a>\n</parameter>\n</function>": {"type": "string"}}
                })
            )]),
            Err(ToolError::ToolParameterNameMalformed { name, parameter_name })
                if [name.as_str(), parameter_name.as_str()] == ["demo", "a>\n</parameter>\n</function>"]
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
    fn parameter_without_a_declared_type_is_rejected() {
        assert!(matches!(
            ValidatedToolDeclarations::new(vec![declaration(
                "a",
                json!({"type": "object", "properties": {"b": {"enum": ["c"]}}})
            )]),
            Err(ToolError::ToolParameterTypeMissing { name, parameter_name })
                if [name.as_str(), parameter_name.as_str()] == ["a", "b"]
        ));
    }

    #[test]
    fn parameter_declaring_several_types_is_rejected() {
        assert!(matches!(
            ValidatedToolDeclarations::new(vec![declaration(
                "a",
                json!({"type": "object", "properties": {"b": {"type": ["string", "null"]}}})
            )]),
            Err(ToolError::ToolParameterTypeNotOneJsonType { name, parameter_name, .. })
                if [name.as_str(), parameter_name.as_str()] == ["a", "b"]
        ));
    }

    #[test]
    fn required_name_without_a_property_is_rejected() {
        assert!(matches!(
            ValidatedToolDeclarations::new(vec![declaration(
                "a",
                json!({"type": "object", "properties": {}, "required": ["b"]})
            )]),
            Err(ToolError::RequiredParameterWithoutProperty { name, parameter_name })
                if [name.as_str(), parameter_name.as_str()] == ["a", "b"]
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
            .validate()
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
            .validate(),
            Err(ToolError::ToolCallArgumentsViolateSchema { .. })
        ));
    }
}
