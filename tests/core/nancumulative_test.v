module core

import vtl
import math

fn test_nancumsum() ! {
    t := vtl.from_1d([1.0, math.nan(), 2.0, 3.0])!
    out := vtl.nancumsum(t)!
    assert out.to_array() == [1.0, 1.0, 3.0, 6.0]
}

fn test_nancumprod() ! {
    t := vtl.from_1d([2.0, math.nan(), 3.0, 4.0])!
    out := vtl.nancumprod(t)!
    assert out.to_array() == [2.0, 2.0, 6.0, 24.0]
}
