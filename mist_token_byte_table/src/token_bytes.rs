#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TokenBytes {
    Text { bytes: Vec<u8>, lossy_text: String },
    Control { content: String },
    Unassigned,
}

impl TokenBytes {
    #[must_use]
    pub fn text(bytes: Vec<u8>) -> Self {
        Self::Text {
            lossy_text: String::from_utf8_lossy(&bytes).into_owned(),
            bytes,
        }
    }
}
