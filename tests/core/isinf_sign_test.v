module core

import vtl
import math

fn test_isposinf() ! {
    t := vtl.from_1d([math.inf(1), math.inf(-1), 0.0, math.nan()])!
    out := vtl.isposinf(t)!
    assert out.to_array() == [true, false, false, false]
}

fn test_isneginf() ! {
    t := vtl.from_1d([math.inf(1), math.inf(-1), 0.0, math.nan()])!
    out := vtl.isneginf(t)!
    assert out.to_array() == [false, true, false, false]
}
