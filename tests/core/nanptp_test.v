module core

import vtl
import math

fn test_nanptp_basic() ! {
    t := vtl.from_1d([3.0, math.nan(), 1.0, 7.0])!
    out := vtl.nanptp(t)!
    assert out == 6.0
}

fn test_nanptp_all_nan() ! {
    t := vtl.from_1d([math.nan(), math.nan()])!
    out := vtl.nanptp(t)!
    assert math.is_nan(out)
}
