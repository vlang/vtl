module core

import vtl

fn test_intersect1d_basic() ! {
    a := vtl.from_1d([1, 2, 3, 4])!
    b := vtl.from_1d([3, 4, 5, 6])!
    out := vtl.intersect1d(a, b)!
    assert out.to_array() == [3, 4]
}

fn test_intersect1d_empty() ! {
    a := vtl.from_1d([1, 2])!
    b := vtl.from_1d([3, 4])!
    out := vtl.intersect1d(a, b)!
    assert out.to_array() == []int{}
}

fn test_intersect1d_duplicates() ! {
    a := vtl.from_1d([1, 1, 2, 2])!
    b := vtl.from_1d([2, 2, 3])!
    out := vtl.intersect1d(a, b)!
    assert out.to_array() == [2]
}
