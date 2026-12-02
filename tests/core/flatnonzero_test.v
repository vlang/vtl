module core

import vtl

fn test_flatnonzero_basic() ! {
    cond := vtl.from_array([false, true, false, true], [2, 2])!
    out := vtl.flatnonzero(cond)!
    assert out.to_array() == [1, 3]
}

fn test_flatnonzero_none() ! {
    cond := vtl.from_1d([false, false])!
    out := vtl.flatnonzero(cond)!
    assert out.to_array() == []int{}
}
