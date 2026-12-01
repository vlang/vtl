module core

import vtl
import math

fn test_nanmin_basic() ! {
    t := vtl.from_1d([5.0, math.nan(), 1.0, 3.0])!
    out := vtl.nanmin(t)!
    assert out == 1.0
}

fn test_nanmin_all_nan() ! {
    t := vtl.from_1d([math.nan(), math.nan()])!
    out := vtl.nanmin(t)!
    assert math.is_nan(out)
}
