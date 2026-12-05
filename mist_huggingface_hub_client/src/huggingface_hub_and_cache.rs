use std::path::PathBuf;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HuggingFaceHubAndCache {
    Environment,
    Declared {
        endpoint: String,
        cache_directory: PathBuf,
    },
}
