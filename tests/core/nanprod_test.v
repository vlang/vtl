module core

import vtl
import math

fn test_nanprod_basic() ! {
    t := vtl.from_1d([2.0, 3.0, math.nan(), 4.0])!
    out := vtl.nanprod(t)!
    assert out == 24.0
}

fn test_nanprod_all_nan() ! {
    t := vtl.from_1d([math.nan(), math.nan()])!
    out := vtl.nanprod(t)!
    assert out == 1.0
}
