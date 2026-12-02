module core

import vtl

fn test_fromfunction_1d() ! {
    out := vtl.fromfunction[int](fn (coords []&vtl.Tensor[int]) !&vtl.Tensor[int] {
        return coords[0]
    }, [3])!
    assert out.to_array() == [0, 1, 2]
}

fn test_fromfunction_2d() ! {
    out := vtl.fromfunction[int](fn (coords []&vtl.Tensor[int]) !&vtl.Tensor[int] {
        return coords[1].broadcast_to([2, 3])!
    }, [2, 3])!
    assert out.to_array() == [0, 1, 2, 0, 1, 2]
}
