module core

import vtl

fn test_ediff1d_basic() ! {
    t := vtl.from_1d([1, 3, 6, 10])!
    d := vtl.ediff1d(t, []int{}, []int{})!
    assert d.to_array() == [2, 3, 4]
}

fn test_ediff1d_begin_end() ! {
    t := vtl.from_1d([1, 3, 6, 10])!
    d := vtl.ediff1d(t, [0], [99])!
    assert d.to_array() == [0, 2, 3, 4, 99]
}

fn test_ediff1d_single() ! {
    t := vtl.from_1d([5])!
    d := vtl.ediff1d(t, []int{}, []int{})!
    assert d.to_array() == []int{}
}
