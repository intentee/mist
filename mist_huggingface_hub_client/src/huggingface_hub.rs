use std::path::PathBuf;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HuggingFaceHub {
    Environment,
    Declared {
        endpoint: String,
        cache_directory: PathBuf,
    },
}
