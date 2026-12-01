module core

import vtl
import math

fn test_nanstd_population() ! {
    t := vtl.from_1d([1.0, 2.0, math.nan(), 3.0, 4.0])!
    out := vtl.nanstd(t, none)!
    assert math.abs(out - 1.118033988749895) < 1e-9
}

fn test_nanstd_ddof() ! {
    t := vtl.from_1d([1.0, 2.0, 3.0, 4.0])!
    out := vtl.nanstd(t, 1)!
    assert math.abs(out - 1.2909944487358056) < 1e-9
}

fn test_nanstd_too_few() ! {
    t := vtl.from_1d([1.0, math.nan()])!
    out := vtl.nanstd(t, 1)!
    assert math.is_nan(out)
}
