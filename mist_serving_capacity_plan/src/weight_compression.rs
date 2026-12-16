use serde::Serialize;

/// Lossless GPU weight compression mode for static BF16 matrices.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightCompression {
    /// Uncompressed raw BF16 weights in VRAM.
    None,
    /// Bit-exact `DFloat11` lossless compression decompressed on the fly into L2-resident staging.
    Dfloat11StaticBf16,
}
