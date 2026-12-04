/// Records the paired bootstrap draws: the 2,000 resamples of whole records of the Kev-27B model card (`jaredpalmer/kev-27b@af0e6d55`, README, Methodology).
pub const BOOTSTRAP_RESAMPLE_COUNT: u32 = 2_000;

/// The zero-based index, among the sorted resampled differences, of the lower end of the 95 % percentile interval: the 2.5th percentile of 2,000 is the 2,000 x 0.025 = 50th value (Efron and Tibshirani, An Introduction to the Bootstrap, 1993, section 13.3).
pub const INTERVAL_LOWER_SORTED_INDEX: usize = 49;

/// The zero-based index, among the sorted resampled differences, of the upper end of the 95 % percentile interval: the 97.5th percentile of 2,000 resampled differences is the 2,000 x 0.975 = 1,950th value (the same section).
pub const INTERVAL_UPPER_SORTED_INDEX: usize = 1_949;

/// The Philox key of the resampling stream: a fixed key makes every interval reproducible bit for bit, and the bootstrap has no other input to derive one from.
pub const RESAMPLING_PHILOX_KEY: [u32; 2] = [0, 0];

/// The number of values one 32-bit Philox4x32-10 output word takes (Salmon et al. 2011, "Parallel random numbers: as easy as 1, 2, 3"): 2^32.
pub const PHILOX_WORD_VALUE_COUNT: u64 = 4_294_967_296;
