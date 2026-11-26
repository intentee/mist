#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HuggingFaceCacheMissPolicy {
    Fail,
    Download,
}
