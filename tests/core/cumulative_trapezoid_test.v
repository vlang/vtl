module core

import vtl

fn test_cumulative_trapezoid_basic() ! {
    y := vtl.from_1d([0.0, 1.0, 2.0, 3.0])!
    out := vtl.cumulative_trapezoid(y, none)!
    assert out.to_array() == [0.0, 0.5, 2.0, 4.5]
}

fn test_cumulative_trapezoid_spacing() ! {
    y := vtl.from_1d([0.0, 1.0, 2.0])!
    out := vtl.cumulative_trapezoid(y, 2.0)!
    assert out.to_array() == [0.0, 1.0, 4.0]
}
