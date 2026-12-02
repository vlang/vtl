module core

import vtl

fn test_diff_with_basic() ! {
    t := vtl.from_1d([1, 3, 6, 10])!
    out := vtl.diff_with(t, none, none)!
    assert out.to_array() == [2, 3, 4]
}

fn test_diff_with_prepend_append() ! {
    t := vtl.from_1d([1, 3, 6])!
    prepend := vtl.from_1d([1])!
    append := vtl.from_1d([4])!
    out := vtl.diff_with(t, prepend, append)!
    assert out.to_array() == [1, 2, 3, 4]
}
