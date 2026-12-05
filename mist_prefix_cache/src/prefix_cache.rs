use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::num::NonZeroUsize;

use crate::eviction_candidate::EvictionCandidate;
use crate::kv_page_insertion::KvPageInsertion;
use crate::prefix_cache_error::PrefixCacheError;
use crate::prefix_node::PrefixNode;
use crate::prefix_node_after_release::PrefixNodeAfterRelease;
use crate::prefix_node_id::PrefixNodeId;
use crate::prefix_node_key::PrefixNodeKey;
use crate::prefix_parent::PrefixParent;
use crate::resumable_prefix::ResumablePrefix;
use crate::state_snapshot::StateSnapshot;
use crate::state_snapshot_attachment::StateSnapshotAttachment;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCache {
    tokens_per_kv_page: NonZeroUsize,
    nodes: BTreeMap<PrefixNodeId, PrefixNode>,
    node_ids_by_key: BTreeMap<PrefixNodeKey, PrefixNodeId>,
    eviction_candidates: BTreeSet<EvictionCandidate>,
    evictable_page_count: u64,
    next_creation_serial: u64,
    use_clock: u64,
}

impl PrefixCache {
    #[must_use]
    pub const fn new(tokens_per_kv_page: NonZeroUsize) -> Self {
        Self {
            tokens_per_kv_page,
            nodes: BTreeMap::new(),
            node_ids_by_key: BTreeMap::new(),
            eviction_candidates: BTreeSet::new(),
            evictable_page_count: 0,
            next_creation_serial: 0,
            use_clock: 0,
        }
    }

    /// # Errors
    ///
    /// Returns [`PrefixCacheError::NodeNotCached`] when the page is not cached.
    pub fn attach_snapshot(
        &mut self,
        node_id: PrefixNodeId,
        snapshot_kv_pages: Vec<u32>,
    ) -> Result<StateSnapshotAttachment, PrefixCacheError> {
        self.nodes
            .get_mut(&node_id)
            .ok_or(PrefixCacheError::NodeNotCached { node_id })
            .map(|PrefixNode { state_snapshot, .. }| {
                if *state_snapshot == StateSnapshot::Absent {
                    *state_snapshot = StateSnapshot::Saved { snapshot_kv_pages };

                    StateSnapshotAttachment::Attached
                } else {
                    StateSnapshotAttachment::NotNeeded {
                        unused_snapshot_kv_pages: snapshot_kv_pages,
                    }
                }
            })
    }

    /// # Errors
    ///
    /// Returns the [`PrefixCacheError`] of a cached page that cannot be retained, of a parent that is not cached or whose child count overflows, or of a use clock or creation serial that overflows.
    pub fn cache_and_retain_kv_page(
        &mut self,
        parent: PrefixParent,
        page_token_ids: Vec<u32>,
        kv_page: u32,
    ) -> Result<KvPageInsertion, PrefixCacheError> {
        let key = PrefixNodeKey {
            parent,
            page_token_ids,
        };

        if let Some(&node_id) = self.node_ids_by_key.get(&key) {
            return self
                .retain(&[node_id])
                .map(|()| KvPageInsertion::AlreadyCached { node_id });
        }

        let node_id = PrefixNodeId {
            creation_serial: self.next_creation_serial,
        };

        self.next_use_tick().and_then(|last_use_tick| {
            self.next_creation_serial
                .checked_add(1)
                .ok_or(PrefixCacheError::CreationSerialOverflow)
                .and_then(|next_creation_serial| {
                    self.next_creation_serial = next_creation_serial;

                    self.increment_child_count(parent)
                })
                .map(|()| {
                    self.node_ids_by_key.insert(key.clone(), node_id);
                    self.nodes.insert(
                        node_id,
                        PrefixNode {
                            node_id,
                            key,
                            kv_page,
                            state_snapshot: StateSnapshot::Absent,
                            retain_count: 1,
                            child_count: 0,
                            last_use_tick,
                        },
                    );

                    KvPageInsertion::Inserted { node_id }
                })
        })
    }

    #[must_use]
    pub const fn evictable_page_count(&self) -> u64 {
        self.evictable_page_count
    }

    /// # Errors
    ///
    /// Returns [`PrefixCacheError::KeyIndexedNodeNotCached`] when a page key names a page that is not cached, or [`PrefixCacheError::ResumableTokenCountOverflow`] when the resumable tokens overflow usize.
    pub fn longest_resumable_prefix(
        &self,
        token_ids: &[u32],
    ) -> Result<ResumablePrefix, PrefixCacheError> {
        let tokens_before_the_last = token_ids.split_last().map_or(&[][..], |(_, rest)| rest);

        tokens_before_the_last
            .chunks_exact(self.tokens_per_kv_page.get())
            .scan(PrefixParent::Root, |parent, page_token_ids| {
                self.node_ids_by_key
                    .get(&PrefixNodeKey {
                        parent: *parent,
                        page_token_ids: page_token_ids.to_vec(),
                    })
                    .map(|&node_id| {
                        *parent = PrefixParent::Node { node_id };

                        node_id
                    })
            })
            .map(|node_id| {
                self.nodes
                    .get(&node_id)
                    .ok_or(PrefixCacheError::KeyIndexedNodeNotCached { node_id })
            })
            .collect::<Result<Vec<&PrefixNode>, PrefixCacheError>>()
            .and_then(|cached_path| {
                let resumable_page_count = cached_path
                    .iter()
                    .rev()
                    .skip_while(|PrefixNode { state_snapshot, .. }| {
                        *state_snapshot == StateSnapshot::Absent
                    })
                    .count();

                resumable_page_count
                    .checked_mul(self.tokens_per_kv_page.get())
                    .ok_or(PrefixCacheError::ResumableTokenCountOverflow {
                        resumable_page_count,
                    })
                    .map(|token_count| ResumablePrefix {
                        token_count,
                        node_path: cached_path
                            .iter()
                            .take(resumable_page_count)
                            .map(|PrefixNode { node_id, .. }| *node_id)
                            .collect(),
                        kv_page_table: cached_path
                            .iter()
                            .take(resumable_page_count)
                            .map(|PrefixNode { kv_page, .. }| *kv_page)
                            .collect(),
                        resume_snapshot_kv_pages: cached_path
                            .iter()
                            .take(resumable_page_count)
                            .next_back()
                            .into_iter()
                            .flat_map(|PrefixNode { state_snapshot, .. }| {
                                state_snapshot.snapshot_kv_pages()
                            })
                            .copied()
                            .collect(),
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`PrefixCacheError`] of an eviction candidate or parent that is not cached, of a parent without the child it loses, or of an evictable page count that falls below zero.
    pub fn reclaim_pages(&mut self, min_page_count: u64) -> Result<Vec<u32>, PrefixCacheError> {
        let mut reclaimed_pages = Vec::new();
        let mut eviction = Ok(());

        while eviction.is_ok()
            && (reclaimed_pages.len() as u64) < min_page_count
            && let Some(EvictionCandidate { node_id, .. }) = self.eviction_candidates.pop_first()
        {
            eviction = self.evict_node(node_id, &mut reclaimed_pages);
        }

        eviction
            .and_then(|()| {
                self.evictable_page_count
                    .checked_sub(reclaimed_pages.len() as u64)
                    .ok_or(PrefixCacheError::EvictablePageCountUnderflow)
            })
            .map(|evictable_page_count| {
                self.evictable_page_count = evictable_page_count;

                reclaimed_pages
            })
    }

    /// # Errors
    ///
    /// Returns the [`PrefixCacheError`] of a page that is not cached or not retained, or of a use clock or evictable page count that overflows.
    pub fn release(&mut self, node_path: &[PrefixNodeId]) -> Result<(), PrefixCacheError> {
        self.next_use_tick().and_then(|last_use_tick| {
            node_path
                .iter()
                .try_for_each(|&node_id| self.release_node(node_id, last_use_tick))
        })
    }

    /// # Errors
    ///
    /// Returns the [`PrefixCacheError`] of a page that is not cached, or of a use clock, retain count or evictable page count that overflows or falls below zero.
    pub fn retain(&mut self, node_path: &[PrefixNodeId]) -> Result<(), PrefixCacheError> {
        self.next_use_tick().and_then(|last_use_tick| {
            node_path
                .iter()
                .try_for_each(|&node_id| self.retain_node(node_id, last_use_tick))
        })
    }

    fn decrement_child_count(
        &mut self,
        parent_node_id: PrefixNodeId,
    ) -> Result<(), PrefixCacheError> {
        self.nodes
            .get_mut(&parent_node_id)
            .ok_or(PrefixCacheError::ParentNodeNotCached { parent_node_id })
            .and_then(|parent_node| {
                parent_node
                    .child_count
                    .checked_sub(1)
                    .ok_or(PrefixCacheError::ChildCountUnderflow {
                        node_id: parent_node_id,
                    })
                    .map(|child_count| {
                        parent_node.child_count = child_count;

                        if parent_node.is_eviction_candidate() {
                            self.eviction_candidates.insert(EvictionCandidate {
                                last_use_tick: parent_node.last_use_tick,
                                node_id: parent_node_id,
                            });
                        }
                    })
            })
    }

    fn evict_node(
        &mut self,
        node_id: PrefixNodeId,
        reclaimed_pages: &mut Vec<u32>,
    ) -> Result<(), PrefixCacheError> {
        self.nodes
            .remove(&node_id)
            .ok_or(PrefixCacheError::EvictionCandidateNotCached { node_id })
            .and_then(
                |PrefixNode {
                     key,
                     kv_page,
                     state_snapshot,
                     ..
                 }| {
                    self.node_ids_by_key.remove(&key);
                    reclaimed_pages.push(kv_page);

                    if let StateSnapshot::Saved { snapshot_kv_pages } = state_snapshot {
                        reclaimed_pages.extend(snapshot_kv_pages);
                    }

                    match key.parent {
                        PrefixParent::Root => Ok(()),
                        PrefixParent::Node {
                            node_id: parent_node_id,
                        } => self.decrement_child_count(parent_node_id),
                    }
                },
            )
    }

    fn increment_child_count(&mut self, parent: PrefixParent) -> Result<(), PrefixCacheError> {
        match parent {
            PrefixParent::Root => Ok(()),
            PrefixParent::Node {
                node_id: parent_node_id,
            } => self
                .nodes
                .get_mut(&parent_node_id)
                .ok_or(PrefixCacheError::ParentNodeNotCached { parent_node_id })
                .and_then(
                    |PrefixNode {
                         last_use_tick,
                         child_count,
                         ..
                     }| {
                        self.eviction_candidates.remove(&EvictionCandidate {
                            last_use_tick: *last_use_tick,
                            node_id: parent_node_id,
                        });

                        child_count
                            .checked_add(1)
                            .ok_or(PrefixCacheError::ChildCountOverflow {
                                node_id: parent_node_id,
                            })
                            .map(|incremented_child_count| *child_count = incremented_child_count)
                    },
                ),
        }
    }

    fn next_use_tick(&mut self) -> Result<u64, PrefixCacheError> {
        self.use_clock
            .checked_add(1)
            .ok_or(PrefixCacheError::UseTickOverflow)
            .inspect(|&use_clock| self.use_clock = use_clock)
    }

    fn release_node(
        &mut self,
        node_id: PrefixNodeId,
        last_use_tick: u64,
    ) -> Result<(), PrefixCacheError> {
        self.nodes
            .get_mut(&node_id)
            .ok_or(PrefixCacheError::NodeNotCached { node_id })
            .and_then(|node| {
                node.retain_count
                    .checked_sub(1)
                    .ok_or(PrefixCacheError::NodeReleasedWithoutRetain { node_id })
                    .and_then(|retain_count| {
                        node.checked_owned_page_count()
                            .ok_or(PrefixCacheError::NodeOwnedPageCountOverflow { node_id })
                            .map(|owned_page_count| {
                                node.retain_count = retain_count;
                                node.last_use_tick = last_use_tick;

                                PrefixNodeAfterRelease {
                                    retain_count_is_zero: retain_count == 0,
                                    childless: node.child_count == 0,
                                    owned_page_count,
                                }
                            })
                    })
            })
            .and_then(
                |PrefixNodeAfterRelease {
                     retain_count_is_zero,
                     childless,
                     owned_page_count,
                 }| {
                    if retain_count_is_zero {
                        self.evictable_page_count
                            .checked_add(owned_page_count)
                            .ok_or(PrefixCacheError::EvictablePageCountOverflow)
                            .map(|evictable_page_count| {
                                self.evictable_page_count = evictable_page_count;

                                if childless {
                                    self.eviction_candidates.insert(EvictionCandidate {
                                        last_use_tick,
                                        node_id,
                                    });
                                }
                            })
                    } else {
                        Ok(())
                    }
                },
            )
    }

    fn retain_node(
        &mut self,
        node_id: PrefixNodeId,
        last_use_tick: u64,
    ) -> Result<(), PrefixCacheError> {
        self.nodes
            .get_mut(&node_id)
            .ok_or(PrefixCacheError::NodeNotCached { node_id })
            .and_then(|node| {
                node.checked_owned_page_count()
                    .ok_or(PrefixCacheError::NodeOwnedPageCountOverflow { node_id })
                    .and_then(|owned_page_count| {
                        if node.retain_count == 0 {
                            self.evictable_page_count
                                .checked_sub(owned_page_count)
                                .ok_or(PrefixCacheError::EvictablePageCountUnderflow)
                                .map(|evictable_page_count| {
                                    self.evictable_page_count = evictable_page_count;
                                    self.eviction_candidates.remove(&EvictionCandidate {
                                        last_use_tick: node.last_use_tick,
                                        node_id,
                                    });
                                })
                        } else {
                            Ok(())
                        }
                    })
                    .and_then(|()| {
                        node.retain_count
                            .checked_add(1)
                            .ok_or(PrefixCacheError::RetainCountOverflow { node_id })
                            .map(|retain_count| {
                                node.retain_count = retain_count;
                                node.last_use_tick = last_use_tick;
                            })
                    })
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::PrefixCache;
    use crate::kv_page_insertion::KvPageInsertion;
    use crate::prefix_cache_error::PrefixCacheError;
    use crate::prefix_node_id::PrefixNodeId;
    use crate::prefix_parent::PrefixParent;
    use crate::resumable_prefix::ResumablePrefix;
    use crate::state_snapshot_attachment::StateSnapshotAttachment;

    fn two_token_page_cache() -> PrefixCache {
        PrefixCache::new(NonZeroUsize::new(2).unwrap())
    }

    fn insert(
        cache: &mut PrefixCache,
        parent: PrefixParent,
        page_token_ids: Vec<u32>,
        kv_page: u32,
    ) -> PrefixNodeId {
        match cache
            .cache_and_retain_kv_page(parent, page_token_ids, kv_page)
            .unwrap()
        {
            KvPageInsertion::Inserted { node_id } | KvPageInsertion::AlreadyCached { node_id } => {
                node_id
            }
        }
    }

    fn child_of(node_id: PrefixNodeId) -> PrefixParent {
        PrefixParent::Node { node_id }
    }

    #[test]
    fn prefix_resumes_only_up_to_the_deepest_snapshot() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);

        insert(&mut cache, child_of(first), vec![3, 4], 11);
        cache.attach_snapshot(first, vec![20]).unwrap();

        assert_eq!(
            cache
                .longest_resumable_prefix(&[1, 2, 3, 4, 7, 8, 9])
                .unwrap(),
            ResumablePrefix {
                token_count: 2,
                node_path: vec![first],
                kv_page_table: vec![10],
                resume_snapshot_kv_pages: vec![20],
            }
        );
    }

    #[test]
    fn final_prompt_token_is_never_resumed_from_the_cache() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        let second = insert(&mut cache, child_of(first), vec![3, 4], 11);

        cache.attach_snapshot(first, vec![20]).unwrap();
        cache.attach_snapshot(second, vec![21]).unwrap();

        assert_eq!(
            cache
                .longest_resumable_prefix(&[1, 2, 3, 4])
                .unwrap()
                .token_count,
            2
        );
    }

    #[test]
    fn inserting_a_cached_page_reports_the_existing_node() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);

        assert_eq!(
            cache
                .cache_and_retain_kv_page(PrefixParent::Root, vec![1, 2], 30)
                .unwrap(),
            KvPageInsertion::AlreadyCached { node_id: first }
        );
    }

    #[test]
    fn second_snapshot_of_a_page_is_not_needed() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);

        cache.attach_snapshot(first, vec![20]).unwrap();

        assert_eq!(
            cache.attach_snapshot(first, vec![21]).unwrap(),
            StateSnapshotAttachment::NotNeeded {
                unused_snapshot_kv_pages: vec![21]
            }
        );
    }

    #[test]
    fn unretained_pages_and_their_snapshots_are_evictable() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        let second = insert(&mut cache, child_of(first), vec![3, 4], 11);

        cache.attach_snapshot(first, vec![20, 21]).unwrap();
        cache.release(&[second]).unwrap();

        assert_eq!(cache.evictable_page_count(), 1);
    }

    #[test]
    fn reclaim_evicts_unretained_leaves_least_recently_used_first() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        let second = insert(&mut cache, child_of(first), vec![3, 4], 11);
        let other = insert(&mut cache, PrefixParent::Root, vec![5, 6], 12);

        cache.attach_snapshot(first, vec![20]).unwrap();
        cache.release(&[first, second]).unwrap();
        cache.release(&[other]).unwrap();

        assert_eq!(cache.reclaim_pages(2).unwrap(), [11, 10, 20]);
    }

    #[test]
    fn retained_parent_of_a_reclaimed_leaf_is_not_reclaimed() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        let second = insert(&mut cache, child_of(first), vec![3, 4], 11);

        cache.release(&[second]).unwrap();

        assert_eq!(cache.reclaim_pages(u64::MAX).unwrap(), [11]);
    }

    #[test]
    fn retained_pages_are_never_reclaimed() {
        let mut cache = two_token_page_cache();
        insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);

        let other = insert(&mut cache, PrefixParent::Root, vec![5, 6], 12);

        cache.release(&[other]).unwrap();

        assert_eq!(cache.reclaim_pages(u64::MAX).unwrap(), [12]);
    }

    #[test]
    fn releasing_a_page_that_is_not_retained_is_rejected() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);

        cache.release(&[first]).unwrap();

        assert_eq!(
            cache.release(&[first]),
            Err(PrefixCacheError::NodeReleasedWithoutRetain { node_id: first })
        );
    }

    #[test]
    fn attaching_a_snapshot_to_an_uncached_node_is_rejected() {
        let node_id = PrefixNodeId { creation_serial: 7 };

        assert_eq!(
            two_token_page_cache().attach_snapshot(node_id, vec![20]),
            Err(PrefixCacheError::NodeNotCached { node_id })
        );
    }
}
