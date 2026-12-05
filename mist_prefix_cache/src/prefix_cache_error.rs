use thiserror::Error;

use crate::prefix_node_id::PrefixNodeId;

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum PrefixCacheError {
    #[error("the parent {node_id:?} of a cached page has more children than usize counts")]
    ChildCountOverflow { node_id: PrefixNodeId },
    #[error("the parent {node_id:?} of an evicted page has no child to lose")]
    ChildCountUnderflow { node_id: PrefixNodeId },
    #[error("the serial of the next cached page overflows u64")]
    CreationSerialOverflow,
    #[error("the count of evictable pages overflows u64")]
    EvictablePageCountOverflow,
    #[error("the count of evictable pages falls below zero")]
    EvictablePageCountUnderflow,
    #[error("the eviction candidate {node_id:?} is not a cached page")]
    EvictionCandidateNotCached { node_id: PrefixNodeId },
    #[error("the page key of {node_id:?} names a page that is not cached")]
    KeyIndexedNodeNotCached { node_id: PrefixNodeId },
    #[error("the page {node_id:?} is not cached")]
    NodeNotCached { node_id: PrefixNodeId },
    #[error("the pages of {node_id:?} and its snapshot overflow u64")]
    NodeOwnedPageCountOverflow { node_id: PrefixNodeId },
    #[error("the page {node_id:?} is released without being retained")]
    NodeReleasedWithoutRetain { node_id: PrefixNodeId },
    #[error("the parent {parent_node_id:?} of a page is not cached")]
    ParentNodeNotCached { parent_node_id: PrefixNodeId },
    #[error("the tokens of {resumable_page_count} resumable pages overflow usize")]
    ResumableTokenCountOverflow { resumable_page_count: usize },
    #[error("the page {node_id:?} is retained more times than usize counts")]
    RetainCountOverflow { node_id: PrefixNodeId },
    #[error("the use ticks of the prefix cache overflow u64")]
    UseTickOverflow,
}
