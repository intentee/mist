use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::num::NonZeroUsize;

use crate::eviction_candidate::EvictionCandidate;
use crate::kv_page_insertion::KvPageInsertion;
use crate::prefix_node::PrefixNode;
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

    pub fn attach_snapshot(
        &mut self,
        node_id: PrefixNodeId,
        snapshot_kv_pages: Vec<u32>,
    ) -> StateSnapshotAttachment {
        match self
            .nodes
            .get_mut(&node_id)
            .filter(|PrefixNode { state_snapshot, .. }| *state_snapshot == StateSnapshot::Absent)
        {
            Some(node) => {
                node.state_snapshot = StateSnapshot::Saved { snapshot_kv_pages };

                StateSnapshotAttachment::Attached
            }
            None => StateSnapshotAttachment::NotNeeded {
                unused_snapshot_kv_pages: snapshot_kv_pages,
            },
        }
    }

    #[must_use]
    pub const fn evictable_page_count(&self) -> u64 {
        self.evictable_page_count
    }

    #[must_use]
    pub fn longest_resumable_prefix(&self, token_ids: &[u32]) -> ResumablePrefix {
        let tokens_before_the_last = token_ids.split_last().map_or(&[][..], |(_, rest)| rest);
        let mut parent = PrefixParent::Root;
        let mut node_path = Vec::new();
        let mut kv_page_table = Vec::new();
        let mut resumable_page_count = 0;
        let mut resume_snapshot_kv_pages: &[u32] = &[];

        for page_token_ids in tokens_before_the_last.chunks_exact(self.tokens_per_kv_page.get()) {
            let Some((&node_id, node)) = self
                .node_ids_by_key
                .get(&PrefixNodeKey {
                    parent,
                    page_token_ids: page_token_ids.to_vec(),
                })
                .and_then(|node_id| self.nodes.get_key_value(node_id))
            else {
                break;
            };

            parent = PrefixParent::Node { node_id };
            node_path.push(node_id);
            kv_page_table.push(node.kv_page);

            if let StateSnapshot::Saved { snapshot_kv_pages } = &node.state_snapshot {
                resumable_page_count = kv_page_table.len();
                resume_snapshot_kv_pages = snapshot_kv_pages;
            }
        }

        node_path.truncate(resumable_page_count);
        kv_page_table.truncate(resumable_page_count);

        ResumablePrefix {
            token_count: resumable_page_count.saturating_mul(self.tokens_per_kv_page.get()),
            node_path,
            kv_page_table,
            resume_snapshot_kv_pages: resume_snapshot_kv_pages.to_vec(),
        }
    }

    pub fn reclaim_pages(&mut self, min_page_count: u64) -> Vec<u32> {
        let mut reclaimed_pages = Vec::new();

        while (reclaimed_pages.len() as u64) < min_page_count
            && let Some(EvictionCandidate { node_id, .. }) = self.eviction_candidates.pop_first()
            && let Some(PrefixNode {
                key,
                kv_page,
                state_snapshot,
                ..
            }) = self.nodes.remove(&node_id)
        {
            self.node_ids_by_key.remove(&key);
            reclaimed_pages.push(kv_page);

            if let StateSnapshot::Saved { snapshot_kv_pages } = state_snapshot {
                reclaimed_pages.extend(snapshot_kv_pages);
            }

            if let PrefixParent::Node {
                node_id: parent_node_id,
            } = key.parent
                && let Some(parent_node) = self.nodes.get_mut(&parent_node_id)
            {
                parent_node.child_count = parent_node.child_count.saturating_sub(1);

                if parent_node.is_eviction_candidate() {
                    self.eviction_candidates.insert(EvictionCandidate {
                        last_use: parent_node.last_use,
                        node_id: parent_node_id,
                    });
                }
            }
        }

        self.evictable_page_count = self
            .evictable_page_count
            .saturating_sub(reclaimed_pages.len() as u64);

        reclaimed_pages
    }

    pub fn release(&mut self, node_path: &[PrefixNodeId]) {
        let last_use = self.next_use();

        for node_id in node_path {
            self.nodes
                .get_mut(node_id)
                .into_iter()
                .filter(|PrefixNode { retain_count, .. }| *retain_count > 0)
                .for_each(|node| {
                    node.retain_count = node.retain_count.saturating_sub(1);
                    node.last_use = last_use;

                    if node.retain_count == 0 {
                        self.evictable_page_count =
                            self.evictable_page_count.saturating_add(node.page_count());

                        if node.child_count == 0 {
                            self.eviction_candidates.insert(EvictionCandidate {
                                last_use,
                                node_id: node.node_id,
                            });
                        }
                    }
                });
        }
    }

    pub fn retain(&mut self, node_path: &[PrefixNodeId]) {
        let last_use = self.next_use();

        for node_id in node_path {
            self.nodes.get_mut(node_id).into_iter().for_each(|node| {
                if node.retain_count == 0 {
                    self.evictable_page_count =
                        self.evictable_page_count.saturating_sub(node.page_count());
                    self.eviction_candidates.remove(&EvictionCandidate {
                        last_use: node.last_use,
                        node_id: node.node_id,
                    });
                }

                node.retain_count = node.retain_count.saturating_add(1);
                node.last_use = last_use;
            });
        }
    }

    pub fn retain_kv_page(
        &mut self,
        parent: PrefixParent,
        page_token_ids: Vec<u32>,
        kv_page: u32,
    ) -> KvPageInsertion {
        let key = PrefixNodeKey {
            parent,
            page_token_ids,
        };

        if let Some(&node_id) = self.node_ids_by_key.get(&key) {
            self.retain(&[node_id]);

            return KvPageInsertion::AlreadyCached { node_id };
        }

        let node_id = PrefixNodeId {
            creation_serial: self.next_creation_serial,
        };
        let last_use = self.next_use();

        self.next_creation_serial = self.next_creation_serial.saturating_add(1);

        if let PrefixParent::Node {
            node_id: parent_node_id,
        } = parent
            && let Some(parent_node) = self.nodes.get_mut(&parent_node_id)
        {
            self.eviction_candidates.remove(&EvictionCandidate {
                last_use: parent_node.last_use,
                node_id: parent_node_id,
            });
            parent_node.child_count = parent_node.child_count.saturating_add(1);
        }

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
                last_use,
            },
        );

        KvPageInsertion::Inserted { node_id }
    }

    const fn next_use(&mut self) -> u64 {
        self.use_clock = self.use_clock.saturating_add(1);

        self.use_clock
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::PrefixCache;
    use crate::kv_page_insertion::KvPageInsertion;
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
        match cache.retain_kv_page(parent, page_token_ids, kv_page) {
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
        cache.attach_snapshot(first, vec![20]);

        assert_eq!(
            cache.longest_resumable_prefix(&[1, 2, 3, 4, 7, 8, 9]),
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

        cache.attach_snapshot(first, vec![20]);
        cache.attach_snapshot(second, vec![21]);

        assert_eq!(cache.longest_resumable_prefix(&[1, 2, 3, 4]).token_count, 2);
    }

    #[test]
    fn inserting_a_cached_page_reports_the_existing_node() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);

        assert_eq!(
            cache.retain_kv_page(PrefixParent::Root, vec![1, 2], 30),
            KvPageInsertion::AlreadyCached { node_id: first }
        );
    }

    #[test]
    fn second_snapshot_of_a_page_is_not_needed() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);

        cache.attach_snapshot(first, vec![20]);

        assert_eq!(
            cache.attach_snapshot(first, vec![21]),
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

        cache.attach_snapshot(first, vec![20, 21]);
        cache.release(&[second]);

        assert_eq!(cache.evictable_page_count(), 1);
    }

    #[test]
    fn reclaim_evicts_unretained_leaves_least_recently_used_first() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        let second = insert(&mut cache, child_of(first), vec![3, 4], 11);
        let other = insert(&mut cache, PrefixParent::Root, vec![5, 6], 12);

        cache.attach_snapshot(first, vec![20]);
        cache.release(&[first, second]);
        cache.release(&[other]);

        assert_eq!(cache.reclaim_pages(2), [11, 10, 20]);
    }

    #[test]
    fn retained_parent_of_a_reclaimed_leaf_is_not_reclaimed() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        let second = insert(&mut cache, child_of(first), vec![3, 4], 11);

        cache.release(&[second]);

        assert_eq!(cache.reclaim_pages(u64::MAX), [11]);
    }

    #[test]
    fn retained_pages_are_never_reclaimed() {
        let mut cache = two_token_page_cache();
        insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);

        let other = insert(&mut cache, PrefixParent::Root, vec![5, 6], 12);

        cache.release(&[other]);

        assert_eq!(cache.reclaim_pages(u64::MAX), [12]);
    }
}
