module core

import vtl

fn test_correlate_full() ! {
    a := vtl.from_1d([1.0, 2.0, 3.0])!
    v := vtl.from_1d([0.0, 1.0, 0.5])!
    out := vtl.correlate(a, v, 'full')!
    assert out.to_array() == [0.5, 2.0, 3.5, 3.0, 0.0]
}

fn test_correlate_valid() ! {
    a := vtl.from_1d([1.0, 2.0, 3.0])!
    v := vtl.from_1d([0.0, 1.0, 0.5])!
    out := vtl.correlate(a, v, 'valid')!
    assert out.to_array() == [3.5]
}
