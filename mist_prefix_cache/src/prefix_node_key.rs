use crate::prefix_parent::PrefixParent;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct PrefixNodeKey {
    pub parent: PrefixParent,
    pub page_token_ids: Vec<u32>,
}
