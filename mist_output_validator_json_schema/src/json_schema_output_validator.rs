use jsonschema::Draft;
use jsonschema::Validator;
use jsonschema::draft202012;
use serde_json::Value;

use crate::json_schema_output_validator_error::JsonSchemaOutputValidatorError;

#[derive(Clone, Debug)]
pub struct JsonSchemaOutputValidator {
    validator: Validator,
}

impl JsonSchemaOutputValidator {
    /// # Errors
    ///
    /// Returns [`JsonSchemaOutputValidatorError::SchemaDraftNotSupported`] when the schema declares a draft other than 2020-12, or [`JsonSchemaOutputValidatorError::SchemaNotCompilable`] when it is not a valid draft 2020-12 schema.
    pub fn new(schema: &Value) -> Result<Self, JsonSchemaOutputValidatorError> {
        match Draft::Draft202012.detect(schema) {
            Draft::Draft202012 => draft202012::new(schema)
                .map(|validator| Self { validator })
                .map_err(Box::new)
                .map_err(JsonSchemaOutputValidatorError::SchemaNotCompilable),
            declared_draft => {
                Err(JsonSchemaOutputValidatorError::SchemaDraftNotSupported { declared_draft })
            }
        }
    }

    /// # Errors
    ///
    /// Returns [`JsonSchemaOutputValidatorError::OutputNotJson`] or [`JsonSchemaOutputValidatorError::OutputViolatesSchema`] when the output is not a JSON document the schema accepts.
    pub fn validate(&self, output_text: &str) -> Result<(), JsonSchemaOutputValidatorError> {
        serde_json::from_str::<Value>(output_text)
            .map_err(JsonSchemaOutputValidatorError::OutputNotJson)
            .and_then(|output| self.validate_value(&output))
    }

    /// # Errors
    ///
    /// Returns [`JsonSchemaOutputValidatorError::OutputViolatesSchema`] when the schema does not accept the value.
    pub fn validate_value(&self, output: &Value) -> Result<(), JsonSchemaOutputValidatorError> {
        self.validator.validate(output).map_err(|violation| {
            JsonSchemaOutputValidatorError::OutputViolatesSchema(Box::new(violation.to_owned()))
        })
    }
}

#[cfg(test)]
mod tests {
    use jsonschema::Draft;
    use serde_json::json;

    use super::JsonSchemaOutputValidator;
    use crate::json_schema_output_validator_error::JsonSchemaOutputValidatorError;

    fn object_with_name_validator() -> JsonSchemaOutputValidator {
        JsonSchemaOutputValidator::new(&json!({
            "type": "object",
            "required": ["name"],
            "properties": {"name": {"type": "string"}}
        }))
        .unwrap()
    }

    #[test]
    fn output_that_matches_the_schema_is_accepted() {
        assert!(matches!(
            object_with_name_validator().validate(r#"{"name": "mist"}"#),
            Ok(())
        ));
    }

    #[test]
    fn output_that_violates_the_schema_is_rejected() {
        assert!(matches!(
            object_with_name_validator().validate(r#"{"name": 1}"#),
            Err(JsonSchemaOutputValidatorError::OutputViolatesSchema(_))
        ));
    }

    #[test]
    fn output_that_is_not_json_is_rejected() {
        assert!(matches!(
            object_with_name_validator().validate("{"),
            Err(JsonSchemaOutputValidatorError::OutputNotJson(_))
        ));
    }

    #[test]
    fn schema_declaring_a_draft_other_than_2020_12_is_rejected() {
        assert!(matches!(
            JsonSchemaOutputValidator::new(&json!({
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object"
            })),
            Err(JsonSchemaOutputValidatorError::SchemaDraftNotSupported {
                declared_draft: Draft::Draft7
            })
        ));
    }

    #[test]
    fn invalid_schema_is_not_compiled() {
        assert!(matches!(
            JsonSchemaOutputValidator::new(&json!({"type": 5})),
            Err(JsonSchemaOutputValidatorError::SchemaNotCompilable(_))
        ));
    }
}
