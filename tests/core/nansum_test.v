module core

import vtl
import math

fn test_nansum_basic() ! {
    t := vtl.from_1d([1.0, 2.0, math.nan(), 3.0])!
    out := vtl.nansum(t)!
    assert out == 6.0
}

fn test_nansum_all_nan() ! {
    t := vtl.from_1d([math.nan(), math.nan()])!
    out := vtl.nansum(t)!
    assert out == 0.0
}
