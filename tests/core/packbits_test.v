module core

import vtl

fn test_packbits_basic() ! {
    a := vtl.from_1d([true, false, true, true, false, false, false, false])!
    out := vtl.packbits(a)!
    assert out.to_array() == [u8(0b10110000)]
}

fn test_packbits_padding() ! {
    a := vtl.from_1d([true, false])!
    out := vtl.packbits(a)!
    assert out.to_array() == [u8(0b10000000)]
}
