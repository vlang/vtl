module core

import vtl

fn test_fix_basic() ! {
    t := vtl.from_1d([1.9, -1.9, 0.5])!
    out := vtl.fix(t)
    assert out.to_array() == [1.0, -1.0, 0.0]
}
