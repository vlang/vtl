module core

import vtl

fn test_atleast_1d() ! {
    scalar := vtl.from_array([7], [])!
    out := vtl.atleast_1d(scalar)!
    assert out.shape == [1]
    assert out.get_nth(0) == 7
}

fn test_atleast_2d() ! {
    v := vtl.from_1d([1, 2, 3])!
    out := vtl.atleast_2d(v)!
    assert out.shape == [1, 3]
}

fn test_atleast_3d() ! {
    m := vtl.from_array([1, 2, 3, 4], [2, 2])!
    out := vtl.atleast_3d(m)!
    assert out.shape == [1, 2, 2]
}

fn test_atleast_unchanged() ! {
    t := vtl.from_1d([1, 2])!
    assert vtl.atleast_1d(t)!.shape == [2]
    assert vtl.atleast_2d(t)!.shape == [1, 2]
}
