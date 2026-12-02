module core

import vtl

fn test_ascontiguousarray_basic() ! {
    t := vtl.from_array([1, 2, 3, 4], [2, 2])!
    out := vtl.ascontiguousarray(t)
    assert out.to_array() == [1, 2, 3, 4]
    assert out.is_row_major_contiguous()
}

fn test_ascontiguousarray_transposed() ! {
    t := vtl.from_array([1, 2, 3, 4], [2, 2])!
    view := t.transpose([1, 0])!
    out := vtl.ascontiguousarray(view)
    assert out.to_array() == [1, 3, 2, 4]
    assert out.is_row_major_contiguous()
}
