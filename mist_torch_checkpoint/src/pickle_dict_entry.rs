#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PickleDictEntry<TValue> {
    pub key: TValue,
    pub value: TValue,
}
