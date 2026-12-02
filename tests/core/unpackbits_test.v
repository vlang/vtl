module core

import vtl

fn test_unpackbits_basic() ! {
    a := vtl.from_1d([u8(0b10110000)])!
    out := vtl.unpackbits(a)!
    assert out.to_array() == [true, false, true, true, false, false, false, false]
}

