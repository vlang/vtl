module core

import vtl

fn test_asfortranarray_basic() ! {
    t := vtl.from_array([1, 2, 3, 4], [2, 2])!
    out := vtl.asfortranarray(t)
    assert out.to_array() == [1, 2, 3, 4]
    assert out.is_col_major_contiguous()
}
