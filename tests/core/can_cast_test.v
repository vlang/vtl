module core

import vtl

fn test_can_cast_basic() ! {
    assert vtl.can_cast(.int32, .float64)
    assert vtl.can_cast(.float32, .complex128)
    assert !vtl.can_cast(.string, .int32)
    assert vtl.can_cast(.string, .string)
}
