module core

import vtl
import math

fn test_nanmean_basic() ! {
    t := vtl.from_1d([1.0, math.nan(), 3.0])!
    out := vtl.nanmean(t)!
    assert out == 2.0
}

fn test_nanmean_all_nan() ! {
    t := vtl.from_1d([math.nan(), math.nan()])!
    out := vtl.nanmean(t)!
    assert math.is_nan(out)
}

fn test_nanmean_empty() ! {
    t := vtl.from_1d([]f64{})!
    out := vtl.nanmean(t)!
    assert math.is_nan(out)
}
