module core

import vtl

fn test_issubdtype_basic() ! {
    assert vtl.issubdtype(.int8, .int64)
    assert vtl.issubdtype(.float32, .float64)
    assert !vtl.issubdtype(.int32, .float64)
    assert vtl.issubdtype(.complex128, .complex128)
}
