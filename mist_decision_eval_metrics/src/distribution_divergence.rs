const MIN_PROBABILITY: f64 = 1e-15;

pub struct DistributionDivergence {
    pub jensen_shannon_nats: f64,
    pub total_variation: f64,
}

impl DistributionDivergence {
    pub fn compute(left: &[f64], right: &[f64]) -> Self {
        let mut js = 0.0;
        let mut l1 = 0.0;
        for (&prob_l, &prob_r) in left.iter().zip(right) {
            let clamped_l = prob_l.max(0.0);
            let clamped_r = prob_r.max(0.0);
            let mid = 0.5 * (clamped_l + clamped_r).max(MIN_PROBABILITY);
            if clamped_l > 0.0 {
                js = (0.5 * clamped_l).mul_add((clamped_l / mid).ln(), js);
            }
            if clamped_r > 0.0 {
                js = (0.5 * clamped_r).mul_add((clamped_r / mid).ln(), js);
            }
            l1 += (clamped_l - clamped_r).abs();
        }
        Self {
            jensen_shannon_nats: js.max(0.0),
            total_variation: 0.5 * l1,
        }
    }
}
