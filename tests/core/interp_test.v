module core

import vtl

fn test_interp_basic() ! {
    x := vtl.from_1d([0.0, 0.5, 1.0, 1.5, 2.0])!
    xp := vtl.from_1d([0.0, 1.0, 2.0])!
    fp := vtl.from_1d([0.0, 10.0, 20.0])!
    out := vtl.interp(x, xp, fp, none, none)!
    assert out.to_array() == [0.0, 5.0, 10.0, 15.0, 20.0]
}

fn test_interp_left_right() ! {
    x := vtl.from_1d([-1.0, 3.0])!
    xp := vtl.from_1d([0.0, 2.0])!
    fp := vtl.from_1d([0.0, 20.0])!
    out := vtl.interp(x, xp, fp, -5.0, 99.0)!
    assert out.to_array() == [-5.0, 99.0]
}

fn test_interp_mismatched() ! {
    x := vtl.from_1d([0.0])!
    xp := vtl.from_1d([0.0, 1.0])!
    fp := vtl.from_1d([0.0])!
    if _ := vtl.interp(x, xp, fp, none, none) {
        assert false, 'expected error'
    }
}
