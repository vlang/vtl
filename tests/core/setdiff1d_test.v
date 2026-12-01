module core

import vtl

fn test_setdiff1d_basic() ! {
    a := vtl.from_1d([1, 2, 3, 4])!
    b := vtl.from_1d([3, 4, 5])!
    out := vtl.setdiff1d(a, b)!
    assert out.to_array() == [1, 2]
}

fn test_setdiff1d_empty() ! {
    a := vtl.from_1d([3, 4])!
    b := vtl.from_1d([1, 2, 3, 4])!
    out := vtl.setdiff1d(a, b)!
    assert out.to_array() == []int{}
}

fn test_setdiff1d_duplicates() ! {
    a := vtl.from_1d([1, 1, 2, 2])!
    b := vtl.from_1d([2])!
    out := vtl.setdiff1d(a, b)!
    assert out.to_array() == [1]
}
