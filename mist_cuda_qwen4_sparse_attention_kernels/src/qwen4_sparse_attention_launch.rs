use crate::qsa_compress_index_keys::QsaCompressIndexKeys;
use crate::qsa_prep_qkv_and_write_kv_pages::QsaPrepQkvAndWriteKvPages;
use crate::qsa_prepare_index_queries::QsaPrepareIndexQueries;
use crate::qsa_score_and_select_groups::QsaScoreAndSelectGroups;
use crate::qsa_sparse_attend_and_gate::QsaSparseAttendAndGate;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Qwen4SparseAttentionLaunch {
    CompressIndexKeys(QsaCompressIndexKeys),
    PrepQkvAndWriteKvPages(QsaPrepQkvAndWriteKvPages),
    PrepareIndexQueries(QsaPrepareIndexQueries),
    ScoreAndSelectGroups(QsaScoreAndSelectGroups),
    SparseAttendAndGate(QsaSparseAttendAndGate),
}
