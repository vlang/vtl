module core

import vtl
import vtl.stats
import math

fn test_nanptp_basic() ! {
	t := vtl.from_1d([3.0, math.nan(), 1.0, 7.0])!
	out := stats.nanptp(t)!
	assert out == 6.0
}

fn test_nanptp_all_nan() ! {
	t := vtl.from_1d([math.nan(), math.nan()])!
	out := stats.nanptp(t)!
	assert math.is_nan(out)
}
