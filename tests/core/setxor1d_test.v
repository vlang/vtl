module core

import vtl

fn test_setxor1d_basic() ! {
    a := vtl.from_1d([1, 2, 3, 4])!
    b := vtl.from_1d([3, 4, 5, 6])!
    out := vtl.setxor1d(a, b)!
    assert out.to_array() == [1, 2, 5, 6]
}

fn test_setxor1d_empty() ! {
    a := vtl.from_1d([1, 2])!
    b := vtl.from_1d([1, 2])!
    out := vtl.setxor1d(a, b)!
    assert out.to_array() == []int{}
}

fn test_setxor1d_duplicates() ! {
    a := vtl.from_1d([1, 1, 2])!
    b := vtl.from_1d([2, 2, 3])!
    out := vtl.setxor1d(a, b)!
    assert out.to_array() == [1, 3]
}
