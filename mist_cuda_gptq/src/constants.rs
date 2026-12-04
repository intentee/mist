/// The failed pivot row before a factorization: `factor_cholesky_diagonal_block` lowers it with `atomicMin` to the first row whose pivot is not positive, so it starts above every row a `u32` column count holds.
pub const NO_FAILED_PIVOT_ROW: u32 = u32::MAX;
