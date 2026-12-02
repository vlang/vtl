module core

import vtl

fn test_rint_basic() ! {
    t := vtl.from_1d([0.5, 1.5, 2.5, -0.5])!
    out := vtl.rint(t)
    assert out.to_array() == [0.0, 2.0, 2.0, -0.0]
}
