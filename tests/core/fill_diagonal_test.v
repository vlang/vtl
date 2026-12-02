module core

import vtl

fn test_fill_diagonal_2d() ! {
    mut a := vtl.from_array([1, 2, 3, 4], [2, 2])!
    vtl.fill_diagonal(mut a, 9)!
    assert a.to_array() == [9, 2, 3, 9]
}

fn test_fill_diagonal_3d() ! {
    mut a := vtl.from_array([0, 0, 0, 0, 0, 0, 0, 0], [2, 2, 2])!
    vtl.fill_diagonal(mut a, 7)!
    assert a.to_array() == [7, 0, 0, 0, 0, 0, 0, 7]
}
