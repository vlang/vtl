module core

import vtl

fn test_tri_basic() ! {
    out := vtl.tri[int](3, none, none)!
    assert out.shape == [3, 3]
    assert out.to_array() == [1, 0, 0, 1, 1, 0, 1, 1, 1]
}

fn test_tri_offset() ! {
    out := vtl.tri[int](3, none, 1)!
    assert out.to_array() == [1, 1, 0, 1, 1, 1, 1, 1, 1]
}
