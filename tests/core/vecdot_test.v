module core

import vtl

fn test_vecdot_1d() ! {
    a := vtl.from_1d([1.0, 2.0, 3.0])!
    b := vtl.from_1d([4.0, 5.0, 6.0])!
    out := vtl.vecdot(a, b)!
    assert out.shape == []
    assert out.get_nth(0) == 32.0
}

fn test_vecdot_2d() ! {
    a := vtl.from_array([1.0, 2.0, 3.0, 4.0], [2, 2])!
    b := vtl.from_array([5.0, 6.0, 7.0, 8.0], [2, 2])!
    out := vtl.vecdot(a, b)!
    assert out.shape == [2]
    assert out.to_array() == [17.0, 53.0]
}
