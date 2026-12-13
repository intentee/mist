use crate::commit_qsa_tail_history::CommitQsaTailHistory;
use crate::compress_index_keys::CompressIndexKeys;
use crate::prepare_index_queries::PrepareIndexQueries;
use crate::prepare_qkv_and_write_kv_pages::PrepareQkvAndWriteKvPages;
use crate::score_and_select_key_blocks::ScoreAndSelectKeyBlocks;
use crate::sparse_attend_and_gate::SparseAttendAndGate;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Qwen4SparseAttentionLaunch {
    CommitQsaTailHistory(CommitQsaTailHistory),
    CompressIndexKeys(CompressIndexKeys),
    PrepareIndexQueries(PrepareIndexQueries),
    PrepareQkvAndWriteKvPages(PrepareQkvAndWriteKvPages),
    ScoreAndSelectKeyBlocks(ScoreAndSelectKeyBlocks),
    SparseAttendAndGate(SparseAttendAndGate),
}
