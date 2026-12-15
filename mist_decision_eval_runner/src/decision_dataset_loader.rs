use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::decision_benchmark_item::DecisionBenchmarkItem;
use crate::decision_eval_runner_error::DecisionEvalRunnerError;

fn missing_field(path: &Path, line_number: usize, field: &'static str) -> DecisionEvalRunnerError {
    DecisionEvalRunnerError::DatasetFieldMissing {
        path: path.to_path_buf(),
        line_number,
        field,
    }
}

fn format_option(key: &str, description: &str) -> String {
    if description.is_empty() || description == key {
        key.to_owned()
    } else {
        format!("{key}: {description}")
    }
}

fn scalar_label_to_string(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(flag) => Some(if *flag { "true" } else { "false" }.to_owned()),
        _ => None,
    }
}

fn state_to_string(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Object(_) | Value::Array(_) => Some(value.to_string()),
        _ => None,
    }
}

fn parse_jsonl_rows(path: &Path) -> Result<Vec<JsonlRow>, DecisionEvalRunnerError> {
    let raw =
        fs::read_to_string(path).map_err(|source| DecisionEvalRunnerError::DatasetReadFailed {
            path: path.to_path_buf(),
            source,
        })?;
    let mut rows = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let line_number = idx.saturating_add(1);
        let value: Value = serde_json::from_str(line).map_err(|source| {
            DecisionEvalRunnerError::DatasetJsonInvalid {
                path: path.to_path_buf(),
                line_number,
                source,
            }
        })?;
        rows.push(JsonlRow { line_number, value });
    }
    Ok(rows)
}

fn parse_eikos_row(
    path: &Path,
    line_number: usize,
    row: &Value,
) -> Result<DecisionBenchmarkItem, DecisionEvalRunnerError> {
    let id = row
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| missing_field(path, line_number, "id"))?
        .to_owned();
    let state = row
        .get("state")
        .and_then(state_to_string)
        .ok_or_else(|| missing_field(path, line_number, "state"))?;
    let criterion = row
        .get("instructions")
        .and_then(Value::as_str)
        .ok_or_else(|| missing_field(path, line_number, "instructions"))?
        .to_owned();
    let expected = row
        .get("expected")
        .and_then(scalar_label_to_string)
        .ok_or_else(|| missing_field(path, line_number, "expected"))?;
    let raw_options = row
        .get("options")
        .and_then(Value::as_array)
        .ok_or_else(|| missing_field(path, line_number, "options"))?;

    let mut options = Vec::with_capacity(raw_options.len());
    let mut true_index = None;
    for (option_idx, opt) in raw_options.iter().enumerate() {
        let label = opt
            .get("label")
            .and_then(scalar_label_to_string)
            .ok_or_else(|| missing_field(path, line_number, "options[].label"))?;
        let description = opt
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if label == expected {
            true_index = Some(option_idx);
        }
        options.push(format_option(&label, description));
    }
    let true_index = true_index.ok_or_else(|| missing_field(path, line_number, "expected"))?;
    let soft_target_probabilities = match row.get("target_probs") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let probs = value
                .as_array()
                .and_then(|arr| arr.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>())
                .filter(|probs| probs.len() == options.len())
                .ok_or_else(|| missing_field(path, line_number, "target_probs"))?;
            Some(probs)
        }
    };

    Ok(DecisionBenchmarkItem {
        group_id: id.clone(),
        id,
        state,
        criterion,
        options,
        true_index,
        abstention_option_index: None,
        option_scores: None,
        soft_target_probabilities,
    })
}

fn parse_jevbench_row(
    path: &Path,
    line_number: usize,
    row: &Value,
) -> Result<DecisionBenchmarkItem, DecisionEvalRunnerError> {
    let id = row
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| missing_field(path, line_number, "id"))?
        .to_owned();
    let group_id = row
        .get("group")
        .and_then(Value::as_str)
        .map_or_else(|| id.clone(), str::to_owned);
    let state = row
        .get("state")
        .and_then(state_to_string)
        .ok_or_else(|| missing_field(path, line_number, "state"))?;
    let question = row
        .get("question")
        .ok_or_else(|| missing_field(path, line_number, "question"))?;
    let criterion = question
        .get("instructions")
        .and_then(Value::as_str)
        .ok_or_else(|| missing_field(path, line_number, "question.instructions"))?
        .to_owned();
    let question_type = question
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("choice");
    let criteria_value = question
        .get("criteria")
        .ok_or_else(|| missing_field(path, line_number, "question.criteria"))?;
    let labels = row
        .get("labels")
        .and_then(Value::as_array)
        .ok_or_else(|| missing_field(path, line_number, "labels"))?;
    let expected = row
        .get("expected")
        .and_then(scalar_label_to_string)
        .ok_or_else(|| missing_field(path, line_number, "expected"))?;

    let mut options = Vec::with_capacity(labels.len());
    let mut parsed_labels = Vec::with_capacity(labels.len());
    let mut true_index = None;
    for (option_idx, label_val) in labels.iter().enumerate() {
        let label = scalar_label_to_string(label_val)
            .ok_or_else(|| missing_field(path, line_number, "labels[]"))?;
        if label == expected {
            true_index = Some(option_idx);
        }
        let desc = match criteria_value {
            Value::Object(map) => {
                let criteria_key = match (question_type, label.as_str()) {
                    ("noul", "no") => "false",
                    ("noul", "yes") => "true",
                    _ => label.as_str(),
                };
                map.get(criteria_key)
                    .and_then(Value::as_str)
                    .unwrap_or_default()
            }
            Value::Array(array) => array
                .get(option_idx)
                .and_then(Value::as_str)
                .unwrap_or_default(),
            _ => {
                return Err(missing_field(path, line_number, "question.criteria"));
            }
        };
        options.push(format_option(&label, desc));
        parsed_labels.push(label);
    }
    let true_index = true_index.ok_or_else(|| missing_field(path, line_number, "expected"))?;
    let option_scores = if question_type == "score" {
        let scores: Vec<f64> = parsed_labels
            .iter()
            .enumerate()
            .map(|(idx, label)| {
                label
                    .parse::<f64>()
                    .ok()
                    .filter(|value| value.is_finite())
                    .unwrap_or_else(|| f64::from(u32::try_from(idx).unwrap_or(u32::MAX)))
            })
            .collect();
        Some(scores)
    } else {
        None
    };

    Ok(DecisionBenchmarkItem {
        id,
        group_id,
        state,
        criterion,
        options,
        true_index,
        abstention_option_index: None,
        option_scores,
        soft_target_probabilities: None,
    })
}

fn parse_kev_question(
    path: &Path,
    line_number: usize,
    question_obj: &Value,
    insufficient_key: Option<&str>,
) -> Result<ParsedKevQuestion, DecisionEvalRunnerError> {
    let criterion = question_obj
        .get("instructions")
        .and_then(Value::as_str)
        .ok_or_else(|| missing_field(path, line_number, "questions[].instructions"))?
        .to_owned();
    let expected = question_obj
        .get("label")
        .and_then(scalar_label_to_string)
        .ok_or_else(|| missing_field(path, line_number, "questions[].label"))?;
    let question_type = question_obj
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("choice");

    let mut options = Vec::new();
    let mut true_index = None;
    let mut abstention_option_index = None;
    let mut option_scores = None;
    match question_obj.get("criteria") {
        Some(Value::Object(criteria)) => {
            options.reserve(criteria.len());
            for (option_idx, (key, desc_val)) in criteria.iter().enumerate() {
                if key == &expected {
                    true_index = Some(option_idx);
                }
                if insufficient_key == Some(key.as_str()) {
                    abstention_option_index = Some(option_idx);
                }
                let desc = desc_val.as_str().unwrap_or_default();
                options.push(format_option(key, desc));
            }
        }
        Some(Value::Array(criteria)) => {
            options.reserve(criteria.len());
            let mut scores = Vec::with_capacity(criteria.len());
            for (option_idx, desc_val) in criteria.iter().enumerate() {
                let key = option_idx.to_string();
                if key == expected {
                    true_index = Some(option_idx);
                }
                let desc = desc_val.as_str().unwrap_or_default();
                options.push(format_option(&key, desc));
                scores.push(f64::from(u32::try_from(option_idx).unwrap_or(u32::MAX)));
            }
            if question_type == "score" {
                option_scores = Some(scores);
            }
        }
        None | Some(Value::Null) if question_type == "noul" => {
            for (option_idx, (key, desc)) in
                [("false", "No"), ("true", "Yes")].into_iter().enumerate()
            {
                if key == expected {
                    true_index = Some(option_idx);
                }
                options.push(format_option(key, desc));
            }
        }
        _ => {
            return Err(missing_field(path, line_number, "questions[].criteria"));
        }
    }
    let true_index =
        true_index.ok_or_else(|| missing_field(path, line_number, "questions[].label"))?;
    Ok(ParsedKevQuestion {
        criterion,
        options,
        true_index,
        abstention_option_index,
        option_scores,
    })
}

fn parse_kev_row(
    path: &Path,
    line_number: usize,
    row: &Value,
    required_split: Option<&str>,
) -> Result<Vec<DecisionBenchmarkItem>, DecisionEvalRunnerError> {
    let meta = row.get("_meta");
    if let Some(split_name) = required_split
        && meta
            .and_then(|value| value.get("split"))
            .and_then(Value::as_str)
            != Some(split_name)
    {
        return Ok(Vec::new());
    }
    let base_id = meta
        .and_then(|value| value.get("id"))
        .and_then(Value::as_str)
        .map_or_else(|| format!("line-{line_number}"), str::to_owned);
    let group_id = meta
        .and_then(|value| value.get("group_id"))
        .and_then(Value::as_str)
        .map_or_else(|| base_id.clone(), str::to_owned);
    let insufficient_key = meta
        .and_then(|value| value.pointer("/facts/insufficient_key"))
        .and_then(Value::as_str);
    let state = row
        .get("state")
        .and_then(state_to_string)
        .ok_or_else(|| missing_field(path, line_number, "state"))?;
    let questions = row
        .get("questions")
        .and_then(Value::as_object)
        .ok_or_else(|| missing_field(path, line_number, "questions"))?;

    let mut items = Vec::with_capacity(questions.len());
    for (question_name, question_obj) in questions {
        let ParsedKevQuestion {
            criterion,
            options,
            true_index,
            abstention_option_index,
            option_scores,
        } = parse_kev_question(path, line_number, question_obj, insufficient_key)?;

        items.push(DecisionBenchmarkItem {
            id: format!("{base_id}::{question_name}"),
            group_id: group_id.clone(),
            state: state.clone(),
            criterion,
            options,
            true_index,
            abstention_option_index,
            option_scores,
            soft_target_probabilities: None,
        });
    }
    Ok(items)
}

struct JsonlRow {
    line_number: usize,
    value: Value,
}

struct ParsedKevQuestion {
    criterion: String,
    options: Vec<String>,
    true_index: usize,
    abstention_option_index: Option<usize>,
    option_scores: Option<Vec<f64>>,
}

/// Pure-Rust deterministic loader for `JevBench`, KEV, and Eikos JSONL decision fixtures.
#[derive(Clone, Copy, Debug)]
pub struct DecisionDatasetLoader;

impl DecisionDatasetLoader {
    /// Loads Eikos JSONL rows with optional soft-label target distributions.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionEvalRunnerError`] on IO, JSON, or schema validation failures.
    pub fn load_eikos_jsonl(
        path: &Path,
        max_items: Option<usize>,
    ) -> Result<Vec<DecisionBenchmarkItem>, DecisionEvalRunnerError> {
        let mut items = Vec::new();
        for JsonlRow { line_number, value } in parse_jsonl_rows(path)? {
            if max_items.is_some_and(|limit| items.len() >= limit) {
                break;
            }
            items.push(parse_eikos_row(path, line_number, &value)?);
        }
        Ok(items)
    }

    /// Loads `JevBench` JSONL rows (`jevbench_easy`, `jevbench_hard`, `jevbench_original`).
    ///
    /// # Errors
    ///
    /// Returns [`DecisionEvalRunnerError`] on IO, JSON, or schema validation failures.
    pub fn load_jevbench_jsonl(
        path: &Path,
    ) -> Result<Vec<DecisionBenchmarkItem>, DecisionEvalRunnerError> {
        parse_jsonl_rows(path)?
            .into_iter()
            .map(|JsonlRow { line_number, value }| parse_jevbench_row(path, line_number, &value))
            .collect()
    }

    /// Loads KEV JSONL rows preserving abstention metadata (`_meta.facts.insufficient_key`) and split filters.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionEvalRunnerError`] on IO, JSON, or schema validation failures.
    pub fn load_kev_jsonl(
        path: &Path,
        required_split: Option<&str>,
        max_items: Option<usize>,
    ) -> Result<Vec<DecisionBenchmarkItem>, DecisionEvalRunnerError> {
        let mut items = Vec::new();
        for JsonlRow { line_number, value } in parse_jsonl_rows(path)? {
            for item in parse_kev_row(path, line_number, &value, required_split)? {
                if max_items.is_some_and(|limit| items.len() >= limit) {
                    return Ok(items);
                }
                items.push(item);
            }
        }
        Ok(items)
    }
}
