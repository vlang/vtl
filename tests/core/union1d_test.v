module core

import vtl

fn test_union1d_basic() ! {
    a := vtl.from_1d([1, 2, 3])!
    b := vtl.from_1d([3, 4, 5])!
    out := vtl.union1d(a, b)!
    assert out.to_array() == [1, 2, 3, 4, 5]
}

fn test_union1d_empty() ! {
    a := vtl.from_1d([]int{})!
    b := vtl.from_1d([1, 2])!
    out := vtl.union1d(a, b)!
    assert out.to_array() == [1, 2]
}

fn test_union1d_duplicates() ! {
    a := vtl.from_1d([1, 1, 2])!
    b := vtl.from_1d([2, 2, 3])!
    out := vtl.union1d(a, b)!
    assert out.to_array() == [1, 2, 3]
}
