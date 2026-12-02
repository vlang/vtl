module core

import vtl

fn test_inner_basic() ! {
    a := vtl.from_1d([1.0, 2.0, 3.0])!
    b := vtl.from_1d([4.0, 5.0, 6.0])!
    out := vtl.inner(a, b)!
    assert out == 32.0
}

fn test_inner_invalid() ! {
    a := vtl.from_array([1.0, 2.0], [1, 2])!
    b := vtl.from_1d([1.0, 2.0])!
    if _ := vtl.inner(a, b) {
        assert false, 'expected error'
    }
}
