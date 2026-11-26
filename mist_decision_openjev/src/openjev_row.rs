use crate::openjev_row_purpose::OpenJevRowPurpose;

#[derive(Clone, Debug, PartialEq)]
pub struct OpenJevRow {
    pub question_index: usize,
    pub option_indices: Vec<usize>,
    pub purpose: OpenJevRowPurpose,
}
