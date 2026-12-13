use mist_token_sampler::row_sampling_mode::RowSamplingMode;

use crate::constants::ROW_SAMPLING_CONFIG_BYTE_COUNT;

const FLAG_IS_GREEDY: u32 = 1 << 0;
const FLAG_HAS_ALLOWED_BITMASK: u32 = 1 << 1;
const FLAG_SPECULATIVE_VERIFY: u32 = 1 << 2;

/// Host-side descriptor serialized into the 48-byte device `RowSamplingConfig` record per readout row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RowSamplingConfig {
    pub mode: RowSamplingMode,
    pub sequence_position: u32,
    pub has_allowed_bitmask: bool,
    pub disallowed_offset: u32,
    pub disallowed_count: u32,
    pub speculative_draft_token_id: Option<u32>,
}

impl RowSamplingConfig {
    #[must_use]
    pub const fn unmasked_greedy() -> Self {
        Self {
            mode: RowSamplingMode::Greedy,
            sequence_position: 0,
            has_allowed_bitmask: false,
            disallowed_offset: 0,
            disallowed_count: 0,
            speculative_draft_token_id: None,
        }
    }

    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; ROW_SAMPLING_CONFIG_BYTE_COUNT] {
        let (temperature, top_p, seed, top_k, greedy_flag) = match self.mode {
            RowSamplingMode::Greedy => (1.0_f64, 1.0_f64, 0_u64, 1_u32, FLAG_IS_GREEDY),
            RowSamplingMode::TopKTopP(spec) => (
                spec.temperature(),
                spec.top_p(),
                spec.seed(),
                spec.top_k().get(),
                0_u32,
            ),
        };
        let mask_flag = if self.has_allowed_bitmask {
            FLAG_HAS_ALLOWED_BITMASK
        } else {
            0
        };
        let (verify_flag, draft_token_id) = match self.speculative_draft_token_id {
            Some(token_id) => (FLAG_SPECULATIVE_VERIFY, token_id),
            None => (0_u32, 0_u32),
        };
        let flags = greedy_flag | mask_flag | verify_flag;

        let t_bytes = temperature.to_le_bytes();
        let p_bytes = top_p.to_le_bytes();
        let s_bytes = seed.to_le_bytes();
        let k_bytes = top_k.to_le_bytes();
        let pos_bytes = self.sequence_position.to_le_bytes();
        let fl_bytes = flags.to_le_bytes();
        let off_bytes = self.disallowed_offset.to_le_bytes();
        let cnt_bytes = self.disallowed_count.to_le_bytes();
        let draft_bytes = draft_token_id.to_le_bytes();

        [
            t_bytes[0],
            t_bytes[1],
            t_bytes[2],
            t_bytes[3],
            t_bytes[4],
            t_bytes[5],
            t_bytes[6],
            t_bytes[7],
            p_bytes[0],
            p_bytes[1],
            p_bytes[2],
            p_bytes[3],
            p_bytes[4],
            p_bytes[5],
            p_bytes[6],
            p_bytes[7],
            s_bytes[0],
            s_bytes[1],
            s_bytes[2],
            s_bytes[3],
            s_bytes[4],
            s_bytes[5],
            s_bytes[6],
            s_bytes[7],
            k_bytes[0],
            k_bytes[1],
            k_bytes[2],
            k_bytes[3],
            pos_bytes[0],
            pos_bytes[1],
            pos_bytes[2],
            pos_bytes[3],
            fl_bytes[0],
            fl_bytes[1],
            fl_bytes[2],
            fl_bytes[3],
            off_bytes[0],
            off_bytes[1],
            off_bytes[2],
            off_bytes[3],
            cnt_bytes[0],
            cnt_bytes[1],
            cnt_bytes[2],
            cnt_bytes[3],
            draft_bytes[0],
            draft_bytes[1],
            draft_bytes[2],
            draft_bytes[3],
        ]
    }
}
