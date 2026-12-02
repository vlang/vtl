module core

import vtl

fn test_divmod_basic() ! {
    a := vtl.from_1d([7.0, -7.0, 7.0])!
    b := vtl.from_1d([3.0, 3.0, -3.0])!
    q, r := vtl.divmod(a, b)!
    assert q.to_array() == [2.0, -3.0, -3.0]
    assert r.to_array() == [1.0, 2.0, -2.0]
}

fn test_divmod_broadcast() ! {
    a := vtl.from_1d([7.0, 8.0])!
    b := vtl.full[f64]([2, 2], 3.0)
    q, r := vtl.divmod(a, b)!
    assert q.shape == [2, 2]
    assert r.to_array() == [1.0, 2.0, 1.0, 2.0]
}
