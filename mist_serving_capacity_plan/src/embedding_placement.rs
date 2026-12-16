use serde::Serialize;

/// Residence of the static token embedding table (`embed_tokens`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingPlacement {
    /// Stored in GPU VRAM.
    Device,
    /// Stored in device-mapped page-locked host RAM (`CU_MEMHOSTALLOC_DEVICEMAP`).
    MappedPinnedHost,
}
