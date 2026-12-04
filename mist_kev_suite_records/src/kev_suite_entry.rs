#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KevSuiteEntry<TValue> {
    pub key: String,
    pub value: TValue,
}
