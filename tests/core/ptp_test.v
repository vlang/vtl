module core

import vtl

fn test_ptp_basic() ! {
    t := vtl.from_1d([3.0, 1.0, 7.0, 2.0])!
    out := vtl.ptp(t)!
    assert out == 6.0
}

fn test_ptp_empty() ! {
    t := vtl.from_1d([]f64{})!
    out := vtl.ptp(t)!
    assert out == 0.0
}

fn test_ptp_single() ! {
    t := vtl.from_1d([5.0])!
    out := vtl.ptp(t)!
    assert out == 0.0
}
