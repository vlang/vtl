module core

import vtl

fn test_matrix_transpose_2d() ! {
    t := vtl.from_array([1, 2, 3, 4], [2, 2])!
    out := vtl.matrix_transpose(t)!
    assert out.to_array() == [1, 3, 2, 4]
}

fn test_matrix_transpose_3d() ! {
    t := vtl.from_array([1, 2, 3, 4, 5, 6, 7, 8], [2, 2, 2])!
    out := vtl.matrix_transpose(t)!
    assert out.shape == [2, 2, 2]
    assert out.to_array() == [1, 3, 2, 4, 5, 7, 6, 8]
}
