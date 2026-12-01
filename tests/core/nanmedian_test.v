module core

import vtl
import math

fn test_nanmedian_basic() ! {
    t := vtl.from_1d([1.0, math.nan(), 3.0])!
    out := vtl.nanmedian(t)!
    assert out == 2.0
}

fn test_nanmedian_even() ! {
    t := vtl.from_1d([1.0, 2.0, 3.0, 4.0])!
    out := vtl.nanmedian(t)!
    assert out == 2.5
}

fn test_nanmedian_all_nan() ! {
    t := vtl.from_1d([math.nan(), math.nan()])!
    out := vtl.nanmedian(t)!
    assert math.is_nan(out)
}
