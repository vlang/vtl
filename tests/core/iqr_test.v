module core

import vtl
import vtl.stats
import math

fn test_iqr_basic() ! {
	t := vtl.from_1d([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])!
	out := stats.iqr(t)!
	// 75th = 4.75, 25th = 2.25 => 2.5
	assert math.abs(out - 2.5) < 1e-9
}
