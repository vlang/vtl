module core

import vtl
import math

fn test_nanmax_basic() ! {
    t := vtl.from_1d([1.0, math.nan(), 5.0, 3.0])!
    out := vtl.nanmax(t)!
    assert out == 5.0
}

fn test_nanmax_all_nan() ! {
    t := vtl.from_1d([math.nan(), math.nan()])!
    out := vtl.nanmax(t)!
    assert math.is_nan(out)
}
