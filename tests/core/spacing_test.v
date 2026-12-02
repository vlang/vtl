module core

import vtl
import math

fn test_spacing_basic() ! {
    t := vtl.from_1d([1.0, -1.0])!
    out := vtl.spacing(t)!
    assert out.to_array() == [2.220446049250313e-16, 2.220446049250313e-16]
}

fn test_spacing_zero() ! {
    t := vtl.from_1d([0.0])!
    out := vtl.spacing(t)!
    assert out.get_nth(0) == math.nextafter(0.0, math.inf(1))
}
