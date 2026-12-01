module core

import vtl

fn test_append_basic() ! {
    a := vtl.from_1d([1, 2])!
    b := vtl.from_1d([3, 4])!
    out := vtl.append(a, b)!
    assert out.to_array() == [1, 2, 3, 4]
}

fn test_append_empty() ! {
    a := vtl.from_1d([]int{})!
    b := vtl.from_1d([1, 2])!
    out := vtl.append(a, b)!
    assert out.to_array() == [1, 2]
}
