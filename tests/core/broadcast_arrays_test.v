module core

import vtl

fn test_broadcast_arrays_basic() ! {
    a := vtl.from_1d([1, 2, 3])!
    b := vtl.from_1d([10])!
    out := vtl.broadcast_arrays([a, b])!
    assert out.len == 2
    assert out[0].shape == [3]
    assert out[1].shape == [3]
    assert out[0].to_array() == [1, 2, 3]
    assert out[1].to_array() == [10, 10, 10]
}

fn test_broadcast_arrays_empty() ! {
    out := vtl.broadcast_arrays([]&vtl.Tensor[int]{})!
    assert out.len == 0
}
