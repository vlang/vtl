module core

import vtl

fn test_fliplr_2d() ! {
    t := vtl.from_array([1, 2, 3, 4], [2, 2])!
    out := vtl.fliplr(t)!
    assert out.to_array() == [2, 1, 4, 3]
}

fn test_fliplr_invalid() ! {
    t := vtl.from_1d([1, 2, 3])!
    if _ := vtl.fliplr(t) {
        assert false, 'expected error'
    }
}
