module core

import vtl

fn test_vdot_basic() ! {
    a := vtl.from_1d([1.0, 2.0, 3.0])!
    b := vtl.from_1d([4.0, 5.0, 6.0])!
    out := vtl.vdot(a, b)!
    assert out == 32.0
}

fn test_vdot_nd() ! {
    a := vtl.from_array([1.0, 2.0, 3.0, 4.0], [2, 2])!
    b := vtl.from_array([5.0, 6.0, 7.0, 8.0], [2, 2])!
    out := vtl.vdot(a, b)!
    assert out == 70.0
}

fn test_vdot_mismatch() ! {
    a := vtl.from_1d([1.0])!
    b := vtl.from_1d([1.0, 2.0])!
    if _ := vtl.vdot(a, b) {
        assert false, 'expected error'
    }
}
