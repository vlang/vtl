module core

import vtl

fn test_isdtype_basic() ! {
    assert vtl.isdtype(.int32, 'int')
    assert vtl.isdtype(.float64, 'real')
    assert vtl.isdtype(.complex128, 'inexact')
    assert !vtl.isdtype(.string, 'numeric')
    assert !vtl.isdtype(.int32, 'uint')
}
