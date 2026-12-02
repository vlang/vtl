module core

import vtl

fn test_cummax() ! {
    t := vtl.from_1d([1, 3, 2, 5])!
    out := vtl.cummax(t)!
    assert out.to_array() == [1, 3, 3, 5]
}

fn test_cummin() ! {
    t := vtl.from_1d([4, 2, 3, 1])!
    out := vtl.cummin(t)!
    assert out.to_array() == [4, 2, 2, 1]
}
