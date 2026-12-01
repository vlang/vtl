module vtl

import vtl.stats

// iqr returns the interquartile range (75th percentile minus 25th percentile)
// of `t`, matching `scipy.stats.iqr` with the default linear interpolation.
pub fn iqr(t &Tensor[f64]) !f64 {
	q75 := stats.quantile_linear(t, 0.75)!
	q25 := stats.quantile_linear(t, 0.25)!
	return q75 - q25
}
