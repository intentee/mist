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
use crate::reclaimed_cache_pages::ReclaimedCachePages;
use crate::resumable_prefix::ResumablePrefix;
use crate::snapshot_eviction_candidate::SnapshotEvictionCandidate;
use crate::state_snapshot::StateSnapshot;
use crate::state_snapshot_attachment::StateSnapshotAttachment;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrefixCache {
    tokens_per_kv_page: NonZeroUsize,
    nodes: BTreeMap<PrefixNodeId, PrefixNode>,
    node_ids_by_key: BTreeMap<PrefixNodeKey, PrefixNodeId>,
    eviction_candidates: BTreeSet<EvictionCandidate>,
    snapshot_eviction_candidates: BTreeSet<SnapshotEvictionCandidate>,
    evictable_kv_page_count: u64,
    evictable_snapshot_page_count: u64,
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
            snapshot_eviction_candidates: BTreeSet::new(),
            evictable_kv_page_count: 0,
            evictable_snapshot_page_count: 0,
            next_creation_serial: 0,
            use_clock: 0,
        }
    }

    /// Attaches a checkpoint snapshot protected from ancestor superseding.
    ///
    /// # Errors
    ///
    /// Returns [`PrefixCacheError::NodeNotCached`] when the page is not cached, or [`PrefixCacheError::EvictablePageCountOverflow`] when the evictable snapshot count overflows.
    pub fn attach_protected_snapshot(
        &mut self,
        node_id: PrefixNodeId,
        snapshot_pages: Vec<u32>,
    ) -> Result<StateSnapshotAttachment, PrefixCacheError> {
        self.attach_snapshot_with_protection(node_id, snapshot_pages, true)
    }

    /// # Errors
    ///
    /// Returns [`PrefixCacheError::NodeNotCached`] when the page is not cached, or [`PrefixCacheError::EvictablePageCountOverflow`] when the evictable snapshot count overflows.
    pub fn attach_snapshot(
        &mut self,
        node_id: PrefixNodeId,
        snapshot_pages: Vec<u32>,
    ) -> Result<StateSnapshotAttachment, PrefixCacheError> {
        self.attach_snapshot_with_protection(node_id, snapshot_pages, false)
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
                .next_use_tick()
                .and_then(|last_use_tick| self.retain_node(node_id, last_use_tick))
                .map(|cached_kv_page| KvPageInsertion::AlreadyCached {
                    node_id,
                    cached_kv_page,
                });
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
                            snapshot_superseded: false,
                            protect_snapshot_from_superseding: false,
                            retain_count: 1,
                            snapshot_retain_count: 0,
                            child_count: 0,
                            last_use_tick,
                        },
                    );

                    KvPageInsertion::Inserted { node_id }
                })
        })
    }

    #[must_use]
    pub const fn evictable_kv_page_count(&self) -> u64 {
        self.evictable_kv_page_count
    }

    #[must_use]
    pub const fn evictable_snapshot_page_count(&self) -> u64 {
        self.evictable_snapshot_page_count
    }

    #[must_use]
    pub const fn evictable_total_page_count(&self) -> u64 {
        self.evictable_kv_page_count
            .saturating_add(self.evictable_snapshot_page_count)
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
                        resume_snapshot_pages: cached_path
                            .iter()
                            .take(resumable_page_count)
                            .next_back()
                            .into_iter()
                            .flat_map(|PrefixNode { state_snapshot, .. }| {
                                state_snapshot.snapshot_pages()
                            })
                            .copied()
                            .collect(),
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`PrefixCacheError`] of an eviction candidate or parent that is not cached, of a parent without the child it loses, or of an evictable page count that falls below zero.
    pub fn reclaim_kv_pages(
        &mut self,
        min_kv_page_count: u64,
    ) -> Result<ReclaimedCachePages, PrefixCacheError> {
        let mut reclaimed = ReclaimedCachePages::default();
        let mut eviction = Ok(());

        while eviction.is_ok()
            && (reclaimed.kv_pages.len() as u64) < min_kv_page_count
            && let Some(EvictionCandidate { node_id, .. }) = self.eviction_candidates.pop_first()
        {
            eviction = self.evict_node(node_id, &mut reclaimed);
        }

        eviction
            .and_then(|()| {
                self.evictable_kv_page_count
                    .checked_sub(reclaimed.kv_pages.len() as u64)
                    .ok_or(PrefixCacheError::EvictablePageCountUnderflow)
            })
            .and_then(|evictable_kv_page_count| {
                self.evictable_snapshot_page_count
                    .checked_sub(reclaimed.snapshot_pages.len() as u64)
                    .ok_or(PrefixCacheError::EvictablePageCountUnderflow)
                    .map(|evictable_snapshot_page_count| {
                        self.evictable_kv_page_count = evictable_kv_page_count;
                        self.evictable_snapshot_page_count = evictable_snapshot_page_count;

                        reclaimed
                    })
            })
    }

    /// Reclaims unretained snapshots without evicting their KV pages, prioritizing superseded interior snapshots before tip snapshots.
    ///
    /// # Errors
    ///
    /// Returns [`PrefixCacheError::EvictionCandidateNotCached`] or [`PrefixCacheError::EvictablePageCountUnderflow`] on internal cache inconsistency.
    pub fn reclaim_snapshots(
        &mut self,
        min_snapshot_page_count: u64,
    ) -> Result<Vec<u32>, PrefixCacheError> {
        let mut reclaimed_snapshot_pages = Vec::new();
        let mut eviction = Ok(());

        while eviction.is_ok()
            && (reclaimed_snapshot_pages.len() as u64) < min_snapshot_page_count
            && let Some(SnapshotEvictionCandidate { node_id, .. }) =
                self.snapshot_eviction_candidates.pop_first()
        {
            eviction = self
                .nodes
                .get_mut(&node_id)
                .ok_or(PrefixCacheError::EvictionCandidateNotCached { node_id })
                .map(
                    |PrefixNode {
                         state_snapshot,
                         snapshot_superseded,
                         ..
                     }| {
                        *snapshot_superseded = false;
                        reclaimed_snapshot_pages.extend(state_snapshot.take_snapshot_pages());
                    },
                );
        }

        eviction
            .and_then(|()| {
                self.evictable_snapshot_page_count
                    .checked_sub(reclaimed_snapshot_pages.len() as u64)
                    .ok_or(PrefixCacheError::EvictablePageCountUnderflow)
            })
            .map(|evictable_snapshot_page_count| {
                self.evictable_snapshot_page_count = evictable_snapshot_page_count;

                reclaimed_snapshot_pages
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

    /// Releases one snapshot retain count on `node_id` without advancing `use_clock`.
    ///
    /// # Errors
    ///
    /// Returns [`PrefixCacheError::NodeNotCached`], [`PrefixCacheError::NodeReleasedWithoutRetain`], or [`PrefixCacheError::EvictablePageCountOverflow`].
    pub fn release_snapshot(&mut self, node_id: PrefixNodeId) -> Result<(), PrefixCacheError> {
        self.nodes
            .get_mut(&node_id)
            .ok_or(PrefixCacheError::NodeNotCached { node_id })
            .and_then(|node| {
                let was_eviction_candidate = node.is_eviction_candidate();
                let previous_candidate = node.snapshot_eviction_candidate();
                let snapshot_page_count = node.state_snapshot.page_count();
                let last_use_tick = node.last_use_tick;

                node.snapshot_retain_count
                    .checked_sub(1)
                    .ok_or(PrefixCacheError::NodeReleasedWithoutRetain { node_id })
                    .map(|snapshot_retain_count| {
                        node.snapshot_retain_count = snapshot_retain_count;

                        (
                            !was_eviction_candidate && node.is_eviction_candidate(),
                            last_use_tick,
                            previous_candidate,
                            node.snapshot_eviction_candidate(),
                            snapshot_page_count,
                        )
                    })
            })
            .and_then(
                |(
                    became_eviction_candidate,
                    last_use_tick,
                    previous_candidate,
                    updated_candidate,
                    snapshot_page_count,
                )| {
                    if became_eviction_candidate {
                        self.eviction_candidates.insert(EvictionCandidate {
                            last_use_tick,
                            node_id,
                        });
                    }

                    self.sync_snapshot_eviction_membership(
                        previous_candidate,
                        updated_candidate,
                        snapshot_page_count,
                    )
                },
            )
    }

    /// # Errors
    ///
    /// Returns the [`PrefixCacheError`] of a page that is not cached, or of a use clock, retain count or evictable page count that overflows or falls below zero.
    pub fn retain(&mut self, node_path: &[PrefixNodeId]) -> Result<(), PrefixCacheError> {
        self.next_use_tick().and_then(|last_use_tick| {
            node_path
                .iter()
                .try_for_each(|&node_id| self.retain_node(node_id, last_use_tick).map(|_| ()))
        })
    }

    /// Retains the snapshot slot of `node_id` so it cannot be reclaimed while a sequence waits to resume from it.
    /// Does not advance `use_clock`; succeeds even when no snapshot is currently attached.
    ///
    /// # Errors
    ///
    /// Returns [`PrefixCacheError::NodeNotCached`], [`PrefixCacheError::RetainCountOverflow`], or [`PrefixCacheError::EvictablePageCountUnderflow`].
    pub fn retain_snapshot(&mut self, node_id: PrefixNodeId) -> Result<(), PrefixCacheError> {
        self.nodes
            .get_mut(&node_id)
            .ok_or(PrefixCacheError::NodeNotCached { node_id })
            .and_then(|node| {
                let was_eviction_candidate = node.is_eviction_candidate();
                let previous_candidate = node.snapshot_eviction_candidate();
                let snapshot_page_count = node.state_snapshot.page_count();
                let last_use_tick = node.last_use_tick;

                node.snapshot_retain_count
                    .checked_add(1)
                    .ok_or(PrefixCacheError::RetainCountOverflow { node_id })
                    .map(|snapshot_retain_count| {
                        node.snapshot_retain_count = snapshot_retain_count;

                        (
                            was_eviction_candidate,
                            last_use_tick,
                            previous_candidate,
                            node.snapshot_eviction_candidate(),
                            snapshot_page_count,
                        )
                    })
            })
            .and_then(
                |(
                    was_eviction_candidate,
                    last_use_tick,
                    previous_candidate,
                    updated_candidate,
                    snapshot_page_count,
                )| {
                    if was_eviction_candidate {
                        self.eviction_candidates.remove(&EvictionCandidate {
                            last_use_tick,
                            node_id,
                        });
                    }

                    self.sync_snapshot_eviction_membership(
                        previous_candidate,
                        updated_candidate,
                        snapshot_page_count,
                    )
                },
            )
    }

    fn attach_snapshot_with_protection(
        &mut self,
        node_id: PrefixNodeId,
        snapshot_pages: Vec<u32>,
        protect_from_superseding: bool,
    ) -> Result<StateSnapshotAttachment, PrefixCacheError> {
        let attachment = self
            .nodes
            .get_mut(&node_id)
            .ok_or(PrefixCacheError::NodeNotCached { node_id })
            .map(|node| {
                if node.state_snapshot == StateSnapshot::Absent {
                    let previous_candidate = node.snapshot_eviction_candidate();
                    node.state_snapshot = StateSnapshot::Saved { snapshot_pages };
                    if protect_from_superseding {
                        node.protect_snapshot_from_superseding = true;
                        node.snapshot_superseded = false;
                    }
                    let snapshot_page_count = node.state_snapshot.page_count();
                    let updated_candidate = node.snapshot_eviction_candidate();

                    (
                        StateSnapshotAttachment::Attached,
                        Some((
                            Some(node.key.parent),
                            previous_candidate,
                            updated_candidate,
                            snapshot_page_count,
                        )),
                    )
                } else if protect_from_superseding && !node.protect_snapshot_from_superseding {
                    let previous_candidate = node.snapshot_eviction_candidate();
                    node.protect_snapshot_from_superseding = true;
                    node.snapshot_superseded = false;
                    let snapshot_page_count = node.state_snapshot.page_count();
                    let updated_candidate = node.snapshot_eviction_candidate();

                    (
                        StateSnapshotAttachment::NotNeeded {
                            unused_snapshot_pages: snapshot_pages,
                        },
                        Some((
                            None,
                            previous_candidate,
                            updated_candidate,
                            snapshot_page_count,
                        )),
                    )
                } else {
                    (
                        StateSnapshotAttachment::NotNeeded {
                            unused_snapshot_pages: snapshot_pages,
                        },
                        None,
                    )
                }
            });

        attachment.and_then(|(attachment, attached_info)| {
            attached_info
                .map_or(
                    Ok(()),
                    |(parent, previous_candidate, updated_candidate, snapshot_page_count)| {
                        self.sync_snapshot_eviction_membership(
                            previous_candidate,
                            updated_candidate,
                            snapshot_page_count,
                        )
                        .and_then(|()| {
                            parent.map_or(Ok(()), |parent_node| {
                                self.mark_ancestors_superseded(parent_node)
                            })
                        })
                    },
                )
                .map(|()| attachment)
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
        ReclaimedCachePages {
            kv_pages,
            snapshot_pages,
        }: &mut ReclaimedCachePages,
    ) -> Result<(), PrefixCacheError> {
        self.nodes
            .remove(&node_id)
            .ok_or(PrefixCacheError::EvictionCandidateNotCached { node_id })
            .and_then(|node| {
                if let Some(snapshot_candidate) = node.snapshot_eviction_candidate() {
                    self.snapshot_eviction_candidates
                        .remove(&snapshot_candidate);
                }

                let PrefixNode {
                    key,
                    kv_page,
                    mut state_snapshot,
                    ..
                } = node;

                self.node_ids_by_key.remove(&key);
                kv_pages.push(kv_page);
                snapshot_pages.extend(state_snapshot.take_snapshot_pages());

                match key.parent {
                    PrefixParent::Root => Ok(()),
                    PrefixParent::Node {
                        node_id: parent_node_id,
                    } => self.decrement_child_count(parent_node_id),
                }
            })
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

    fn mark_ancestors_superseded(
        &mut self,
        mut parent: PrefixParent,
    ) -> Result<(), PrefixCacheError> {
        let mut status = Ok(());

        while status.is_ok()
            && let PrefixParent::Node {
                node_id: ancestor_id,
            } = parent
            && let Some(ancestor) = self.nodes.get_mut(&ancestor_id)
        {
            let next_parent = ancestor.key.parent;

            if !ancestor.protect_snapshot_from_superseding && ancestor.child_count <= 1 {
                let previous_candidate = ancestor.snapshot_eviction_candidate();
                let snapshot_page_count = ancestor.state_snapshot.page_count();

                ancestor.snapshot_superseded = true;
                let updated_candidate = ancestor.snapshot_eviction_candidate();

                status = self.sync_snapshot_eviction_membership(
                    previous_candidate,
                    updated_candidate,
                    snapshot_page_count,
                );
            }
            parent = next_parent;
        }

        status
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
                let previous_snapshot_candidate = node.snapshot_eviction_candidate();

                node.retain_count
                    .checked_sub(1)
                    .ok_or(PrefixCacheError::NodeReleasedWithoutRetain { node_id })
                    .map(|retain_count| {
                        node.retain_count = retain_count;
                        node.last_use_tick = last_use_tick;

                        PrefixNodeAfterRelease {
                            retain_count_is_zero: retain_count == 0,
                            is_eviction_candidate: node.is_eviction_candidate(),
                            snapshot_page_count: node.state_snapshot.page_count(),
                            previous_snapshot_candidate,
                            updated_snapshot_candidate: node.snapshot_eviction_candidate(),
                        }
                    })
            })
            .and_then(
                |PrefixNodeAfterRelease {
                     retain_count_is_zero,
                     is_eviction_candidate,
                     snapshot_page_count,
                     previous_snapshot_candidate,
                     updated_snapshot_candidate,
                 }| {
                    let kv_update = if retain_count_is_zero {
                        self.evictable_kv_page_count
                            .checked_add(1)
                            .ok_or(PrefixCacheError::EvictablePageCountOverflow)
                            .map(|evictable_kv_page_count| {
                                self.evictable_kv_page_count = evictable_kv_page_count;

                                if is_eviction_candidate {
                                    self.eviction_candidates.insert(EvictionCandidate {
                                        last_use_tick,
                                        node_id,
                                    });
                                }
                            })
                    } else {
                        Ok(())
                    };

                    kv_update.and_then(|()| {
                        self.sync_snapshot_eviction_membership(
                            previous_snapshot_candidate,
                            updated_snapshot_candidate,
                            snapshot_page_count,
                        )
                    })
                },
            )
    }

    fn retain_node(
        &mut self,
        node_id: PrefixNodeId,
        last_use_tick: u64,
    ) -> Result<u32, PrefixCacheError> {
        self.nodes
            .get_mut(&node_id)
            .ok_or(PrefixCacheError::NodeNotCached { node_id })
            .and_then(|node| {
                let kv_page = node.kv_page;
                let was_unretained = node.retain_count == 0;
                let previous_last_use_tick = node.last_use_tick;
                let previous_snapshot_candidate = node.snapshot_eviction_candidate();
                let snapshot_page_count = node.state_snapshot.page_count();

                node.retain_count
                    .checked_add(1)
                    .ok_or(PrefixCacheError::RetainCountOverflow { node_id })
                    .map(|retain_count| {
                        node.retain_count = retain_count;
                        node.last_use_tick = last_use_tick;

                        (
                            kv_page,
                            was_unretained,
                            previous_last_use_tick,
                            previous_snapshot_candidate,
                            node.snapshot_eviction_candidate(),
                            snapshot_page_count,
                        )
                    })
            })
            .and_then(
                |(
                    kv_page,
                    was_unretained,
                    previous_last_use_tick,
                    previous_snapshot_candidate,
                    updated_snapshot_candidate,
                    snapshot_page_count,
                )| {
                    let kv_update = if was_unretained {
                        self.evictable_kv_page_count
                            .checked_sub(1)
                            .ok_or(PrefixCacheError::EvictablePageCountUnderflow)
                            .map(|evictable_kv_page_count| {
                                self.evictable_kv_page_count = evictable_kv_page_count;
                                self.eviction_candidates.remove(&EvictionCandidate {
                                    last_use_tick: previous_last_use_tick,
                                    node_id,
                                });
                            })
                    } else {
                        Ok(())
                    };

                    kv_update
                        .and_then(|()| {
                            self.sync_snapshot_eviction_membership(
                                previous_snapshot_candidate,
                                updated_snapshot_candidate,
                                snapshot_page_count,
                            )
                        })
                        .map(|()| kv_page)
                },
            )
    }

    fn sync_snapshot_eviction_membership(
        &mut self,
        previous_candidate: Option<SnapshotEvictionCandidate>,
        updated_candidate: Option<SnapshotEvictionCandidate>,
        snapshot_page_count: u64,
    ) -> Result<(), PrefixCacheError> {
        match (previous_candidate, updated_candidate) {
            (Some(previous), Some(updated)) => {
                if previous != updated {
                    self.snapshot_eviction_candidates.remove(&previous);
                    self.snapshot_eviction_candidates.insert(updated);
                }

                Ok(())
            }
            (Some(previous), None) => self
                .evictable_snapshot_page_count
                .checked_sub(snapshot_page_count)
                .ok_or(PrefixCacheError::EvictablePageCountUnderflow)
                .map(|evictable_snapshot_page_count| {
                    self.evictable_snapshot_page_count = evictable_snapshot_page_count;
                    self.snapshot_eviction_candidates.remove(&previous);
                }),
            (None, Some(updated)) => self
                .evictable_snapshot_page_count
                .checked_add(snapshot_page_count)
                .ok_or(PrefixCacheError::EvictablePageCountOverflow)
                .map(|evictable_snapshot_page_count| {
                    self.evictable_snapshot_page_count = evictable_snapshot_page_count;
                    self.snapshot_eviction_candidates.insert(updated);
                }),
            (None, None) => Ok(()),
        }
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
    use crate::reclaimed_cache_pages::ReclaimedCachePages;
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
            KvPageInsertion::Inserted { node_id }
            | KvPageInsertion::AlreadyCached { node_id, .. } => node_id,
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
                resume_snapshot_pages: vec![20],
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
            KvPageInsertion::AlreadyCached {
                node_id: first,
                cached_kv_page: 10,
            }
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
                unused_snapshot_pages: vec![21]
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

        assert_eq!(cache.evictable_kv_page_count(), 1);
        assert_eq!(cache.evictable_snapshot_page_count(), 0);
        assert_eq!(cache.evictable_total_page_count(), 1);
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

        assert_eq!(
            cache.reclaim_kv_pages(2).unwrap(),
            ReclaimedCachePages {
                kv_pages: vec![11, 10],
                snapshot_pages: vec![20],
            }
        );
    }

    #[test]
    fn reclaim_snapshots_evicts_superseded_interior_snapshots_before_tips_without_evicting_kv_pages()
     {
        let mut cache = two_token_page_cache();
        let older_other = insert(&mut cache, PrefixParent::Root, vec![9, 9], 19);
        cache.attach_snapshot(older_other, vec![29]).unwrap();
        cache.release(&[older_other]).unwrap();

        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        cache.attach_snapshot(first, vec![20]).unwrap();
        cache.release(&[first]).unwrap();

        let second = insert(&mut cache, child_of(first), vec![3, 4], 11);
        cache.attach_snapshot(second, vec![21]).unwrap();
        cache.release(&[second]).unwrap();

        assert_eq!(cache.evictable_kv_page_count(), 3);
        assert_eq!(cache.evictable_snapshot_page_count(), 3);

        assert_eq!(cache.reclaim_snapshots(1).unwrap(), vec![20]);
        assert_eq!(cache.evictable_kv_page_count(), 3);
        assert_eq!(cache.evictable_snapshot_page_count(), 2);

        assert_eq!(
            cache.longest_resumable_prefix(&[1, 2, 3, 4, 5]).unwrap(),
            ResumablePrefix {
                token_count: 4,
                node_path: vec![first, second],
                kv_page_table: vec![10, 11],
                resume_snapshot_pages: vec![21],
            }
        );

        assert_eq!(cache.reclaim_snapshots(1).unwrap(), vec![29]);
        assert_eq!(cache.reclaim_snapshots(1).unwrap(), vec![21]);
        assert_eq!(cache.evictable_snapshot_page_count(), 0);
    }

    #[test]
    fn retained_parent_of_a_reclaimed_leaf_is_not_reclaimed() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        let second = insert(&mut cache, child_of(first), vec![3, 4], 11);

        cache.release(&[second]).unwrap();

        assert_eq!(
            cache.reclaim_kv_pages(u64::MAX).unwrap(),
            ReclaimedCachePages {
                kv_pages: vec![11],
                snapshot_pages: Vec::new(),
            }
        );
    }

    #[test]
    fn retained_pages_are_never_reclaimed() {
        let mut cache = two_token_page_cache();
        insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);

        let other = insert(&mut cache, PrefixParent::Root, vec![5, 6], 12);

        cache.release(&[other]).unwrap();

        assert_eq!(
            cache.reclaim_kv_pages(u64::MAX).unwrap(),
            ReclaimedCachePages {
                kv_pages: vec![12],
                snapshot_pages: Vec::new(),
            }
        );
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

    #[test]
    fn superseded_snapshot_on_a_retained_node_is_reclaimable_unless_snapshot_pinned() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        let second = insert(&mut cache, child_of(first), vec![3, 4], 11);

        cache.attach_snapshot(first, vec![20]).unwrap();
        assert_eq!(cache.evictable_snapshot_page_count(), 0);

        cache.retain_snapshot(first).unwrap();
        cache.attach_snapshot(second, vec![21]).unwrap();
        assert_eq!(cache.evictable_snapshot_page_count(), 0);

        cache.release_snapshot(first).unwrap();
        assert_eq!(cache.evictable_snapshot_page_count(), 1);
        assert_eq!(cache.reclaim_snapshots(1).unwrap(), vec![20]);
        assert_eq!(cache.evictable_snapshot_page_count(), 0);
        assert_eq!(cache.evictable_kv_page_count(), 0);
    }

    #[test]
    fn releasing_an_unpinned_or_uncached_snapshot_is_rejected() {
        let mut cache = two_token_page_cache();
        let first = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        let missing = PrefixNodeId { creation_serial: 9 };

        assert_eq!(
            cache.release_snapshot(first),
            Err(PrefixCacheError::NodeReleasedWithoutRetain { node_id: first })
        );
        assert_eq!(
            cache.retain_snapshot(missing),
            Err(PrefixCacheError::NodeNotCached { node_id: missing })
        );
        assert_eq!(
            cache.release_snapshot(missing),
            Err(PrefixCacheError::NodeNotCached { node_id: missing })
        );
    }

    #[test]
    fn snapshot_retain_blocks_and_unblocks_leaf_kv_eviction() {
        let mut cache = two_token_page_cache();
        let leaf = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        cache.attach_snapshot(leaf, vec![20]).unwrap();
        cache.release(&[leaf]).unwrap();

        cache.retain_snapshot(leaf).unwrap();
        assert_eq!(
            cache.reclaim_kv_pages(1).unwrap(),
            ReclaimedCachePages::default()
        );

        cache.release_snapshot(leaf).unwrap();
        assert_eq!(
            cache.reclaim_kv_pages(1).unwrap(),
            ReclaimedCachePages {
                kv_pages: vec![10],
                snapshot_pages: vec![20],
            }
        );
    }

    #[test]
    fn shared_checkpoints_and_branch_junctions_resist_ancestor_superseding() {
        let mut cache = two_token_page_cache();
        let root_page = insert(&mut cache, PrefixParent::Root, vec![1, 2], 10);
        let child_a = insert(
            &mut cache,
            PrefixParent::Node { node_id: root_page },
            vec![3, 4],
            11,
        );

        assert_eq!(
            cache
                .attach_protected_snapshot(root_page, vec![20])
                .unwrap(),
            StateSnapshotAttachment::Attached
        );
        cache.attach_snapshot(child_a, vec![21]).unwrap();
        assert_eq!(cache.evictable_snapshot_page_count(), 0);

        cache.release(&[root_page, child_a]).unwrap();
        assert_eq!(cache.evictable_snapshot_page_count(), 2);

        let mut promoted_cache = two_token_page_cache();
        let prefix = insert(&mut promoted_cache, PrefixParent::Root, vec![1, 2], 10);
        let suffix = insert(
            &mut promoted_cache,
            PrefixParent::Node { node_id: prefix },
            vec![3, 4],
            11,
        );
        promoted_cache.attach_snapshot(prefix, vec![30]).unwrap();
        promoted_cache.attach_snapshot(suffix, vec![31]).unwrap();
        assert_eq!(promoted_cache.evictable_snapshot_page_count(), 1);

        assert_eq!(
            promoted_cache
                .attach_protected_snapshot(prefix, vec![99])
                .unwrap(),
            StateSnapshotAttachment::NotNeeded {
                unused_snapshot_pages: vec![99],
            }
        );
        assert_eq!(promoted_cache.evictable_snapshot_page_count(), 0);

        let mut reclaimed_cache = two_token_page_cache();
        let first = insert(&mut reclaimed_cache, PrefixParent::Root, vec![1, 2], 10);
        let second = insert(
            &mut reclaimed_cache,
            PrefixParent::Node { node_id: first },
            vec![3, 4],
            11,
        );
        reclaimed_cache.attach_snapshot(first, vec![40]).unwrap();
        reclaimed_cache.attach_snapshot(second, vec![41]).unwrap();
        assert_eq!(reclaimed_cache.reclaim_snapshots(1).unwrap(), vec![40]);
        assert_eq!(
            reclaimed_cache.attach_snapshot(first, vec![42]).unwrap(),
            StateSnapshotAttachment::Attached
        );
        assert_eq!(reclaimed_cache.evictable_snapshot_page_count(), 0);
    }
}
