module core

import vtl

fn test_flipud_2d() ! {
    t := vtl.from_array([1, 2, 3, 4], [2, 2])!
    out := vtl.flipud(t)!
    assert out.to_array() == [3, 4, 1, 2]
}

fn test_flipud_1d() ! {
    t := vtl.from_1d([1, 2, 3])!
    out := vtl.flipud(t)!
    assert out.to_array() == [3, 2, 1]
}
