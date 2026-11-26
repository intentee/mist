use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;

pub struct CompiledJsonObjectFormat<TTokenConstraint> {
    pub validator: JsonSchemaOutputValidator,
    pub token_constraint: TTokenConstraint,
}
