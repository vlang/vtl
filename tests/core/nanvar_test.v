module core

import vtl
import math

fn test_nanvar_population() ! {
    t := vtl.from_1d([1.0, 2.0, math.nan(), 3.0, 4.0])!
    out := vtl.nanvar(t, none)!
    assert math.abs(out - 1.25) < 1e-9
}

fn test_nanvar_ddof() ! {
    t := vtl.from_1d([1.0, 2.0, 3.0, 4.0])!
    out := vtl.nanvar(t, 1)!
    assert math.abs(out - 1.6666666666666667) < 1e-9
}

fn test_nanvar_all_nan() ! {
    t := vtl.from_1d([math.nan(), math.nan()])!
    out := vtl.nanvar(t, none)!
    assert math.is_nan(out)
}
