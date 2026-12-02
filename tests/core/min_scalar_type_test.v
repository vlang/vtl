module core

import vtl

fn test_min_scalar_type_basic() ! {
    assert vtl.min_scalar_type(5) == vtl.DType.uint8
    assert vtl.min_scalar_type(1000) == vtl.DType.uint16
    assert vtl.min_scalar_type(-5) == vtl.DType.int8
    assert vtl.min_scalar_type(-100000) == vtl.DType.int32
}
