module core

import vtl

fn test_binary_repr_basic() ! {
    out := vtl.binary_repr(3, none)!
    assert out == '11'
}

fn test_binary_repr_zero() ! {
    out := vtl.binary_repr(0, none)!
    assert out == '0'
}

fn test_binary_repr_width() ! {
    out := vtl.binary_repr(3, 4)!
    assert out == '0011'
}

fn test_binary_repr_negative() ! {
    out := vtl.binary_repr(-3, 4)!
    assert out == '1101'
}
