module core

import vtl

fn test_diagflat_basic() ! {
    v := vtl.from_1d([1, 2, 3])!
    out := vtl.diagflat(v, none)!
    assert out.shape == [3, 3]
    assert out.to_array() == [1, 0, 0, 0, 2, 0, 0, 0, 3]
}

fn test_diagflat_offset() ! {
    v := vtl.from_1d([1, 2])!
    out := vtl.diagflat(v, 1)!
    assert out.shape == [3, 3]
    assert out.to_array() == [0, 1, 0, 0, 0, 2, 0, 0, 0]
}
