use std::num::NonZeroU16;

/// The query, key and value blocks of the packed input projection of `torch.nn.MultiheadAttention`, whose `in_proj_weight` is `(3 * embed_dim, embed_dim)`. The published `joint_schema_model.py` of `Cloudflare/clef-flash` at `22b75507` builds Clef's attention from it.
pub const ATTENTION_IN_PROJECTION_BLOCK_COUNT: NonZeroU16 = NonZeroU16::MIN.saturating_add(2);

/// Clef's question types, one type-embedding row each in the order `QUESTION_TYPE_COUNT = {"noul": 0, "choice": 1, "score": 2}`: `torch.nn.Embedding(3, width)` in the published `joint_schema_model.py` of `Cloudflare/clef-flash` at `22b75507`.
pub const QUESTION_TYPE_COUNT: NonZeroU16 = NonZeroU16::MIN.saturating_add(2);

/// The blocks of the residual scorer's input, the field, the option, their product and their absolute difference: `torch.nn.Linear(width * 4, width)` in the published `joint_schema_model.py` of `Cloudflare/clef-flash` at `22b75507`.
pub const RESIDUAL_FEATURE_BLOCK_COUNT: NonZeroU16 = NonZeroU16::MIN.saturating_add(3);
