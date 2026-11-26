use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct AddedToken {
    pub id: usize,
    pub content: String,
}
