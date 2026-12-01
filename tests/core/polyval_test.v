module core

import vtl

fn test_polyval_basic() ! {
    p := [2.0, 3.0, 4.0]
    x := vtl.from_1d([0.0, 1.0, 2.0])!
    out := vtl.polyval(p, x)!
    assert out.to_array() == [4.0, 9.0, 18.0]
}

fn test_polyval_empty() ! {
    x := vtl.from_1d([1.0, 2.0])!
    out := vtl.polyval([]f64{}, x)!
    assert out.to_array() == [0.0, 0.0]
}
