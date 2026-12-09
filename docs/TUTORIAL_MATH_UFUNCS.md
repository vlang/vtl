# Elementwise Math and NumPy Ufuncs

VTL provides elementwise math operations on tensors, including decomposition of
floating-point values into integer/fractional parts or binary mantissas and
exponents.

## Square

`Tensor.square()` returns an elementwise square in the input dtype and shape.
It supports numeric, boolean, and complex tensors:

```v
import vtl

values := vtl.from_1d[f64]([1.5, -2.0])!
squared := values.square()!
println(squared.to_array()) // [2.25, 4.0]
```

## Reciprocal

`Tensor.reciprocal()` computes `1/x` elementwise for f32/f64 tensors and
preserves the input shape and dtype. It follows IEEE behavior: signed zeros
produce signed infinities, infinities produce signed zeros, and NaNs propagate.
Integer and complex inputs are rejected rather than implicitly promoted.

```v
import vtl

values := vtl.from_1d[f64]([0.5, -2.0, 4.0])!
inverse := values.reciprocal()!
println(inverse.to_array()) // [2.0, -0.5, 0.25]
```

## Promoted square and cube roots

`vtl.sqrt_promoted[R, T](values)` and `vtl.cbrt_promoted[R, T](values)` return
floating-point square and cube roots. They return f64 for f64 or
32-bit-and-wider integer inputs, and f32 otherwise. NumPy's float16 results for
booleans and 8-bit integers are widened because VTL does not support float16.
The output type is explicit and validated:

```v
import vtl

values := vtl.from_1d[i32]([1, 2, 9])!
roots := vtl.sqrt_promoted[f64, i32](values)!
println(roots.to_array()) // [1.0, 1.414..., 3.0]

signed_values := vtl.from_1d[i16]([-8, 0, 27])!
cube_roots := vtl.cbrt_promoted[f32, i16](signed_values)!
println(cube_roots.to_array()) // [-2.0, 0.0, 3.0]
```

Complex and string inputs are unsupported. The same-dtype `Tensor.sqrt()` and
`Tensor.cbrt()` methods remain available for compatibility; use the promoted
functions when NumPy-style integer output is needed.

## Promoted binary arithmetic

The `*_promoted[R, T, U]` arithmetic functions validate an explicit result
type. When the result dtype should be chosen at runtime, use
`binary_promoted_auto` for tensor pairs, or `scalar_promoted_auto` and
`scalar_left_promoted_auto` for weak scalars in either operand order. These
functions accept a `PromotedArithmetic` operation and return a `PromotedTensor`
sum type, so the selected dtype is available through `promoted_tensor_dtype`
and the concrete tensor can be selected with a type match. Boolean addition
and multiplication preserve boolean results for boolean pairs; boolean
subtraction is rejected, and mixed boolean/numeric arithmetic uses the numeric
dtype.

```v
import vtl

flags := vtl.from_1d[bool]([true, false])!
counts := vtl.from_1d[i8]([3, 4])!
sum := vtl.binary_promoted_auto(flags, counts, .add)!
println(vtl.promoted_tensor_dtype(sum)) // int8
if sum is &vtl.Tensor[i8] {
	typed_sum := sum as &vtl.Tensor[i8]
	println(typed_sum.to_array()) // [4, 4]
}
difference := vtl.scalar_left_promoted_auto(1, flags, .subtract)!
println(vtl.promoted_tensor_dtype(difference)) // native_int
```

## Promoted tensor power

`vtl.pow_promoted[R, T, U](bases, exponents)` broadcasts its tensor operands
and requires `R` to match NumPy's power result dtype: numeric pairs use
`promote_types(dtype_of[T](), dtype_of[U]())`, while boolean pairs return
`int8`. Integer results use exact-width wrapping arithmetic; a negative integer
exponent returns an error. Floating results preserve IEEE special values and
signed-zero behavior. A 64-bit integer operand paired with a floating output
is rejected rather than silently rounded. Complex inputs use the principal
branch and return complex128, including branch-cut behavior for negative real
bases with signed-zero imaginary components. String inputs are unsupported;
`float_power_promoted` remains real-only.

```v
import vtl

bases := vtl.from_2d[i16]([[2], [3]])!
exponents := vtl.from_1d[f32]([2.0, 3.0, 0.0])!
values := vtl.pow_promoted[f32, i16, f32](bases, exponents)!
println(values.to_array()) // [4.0, 8.0, 1.0, 9.0, 27.0, 1.0]
```

Complex powers also use explicit output promotion:

```v
import math.complex
import vtl

bases := vtl.from_1d[complex.Complex]([
	complex.complex(-1.0, 0.0),
	complex.complex(-1.0, -0.0),
])!
exponents := vtl.from_1d[complex.Complex]([
	complex.complex(0.5, 0.0),
	complex.complex(0.5, 0.0),
])!
roots := vtl.pow_promoted[complex.Complex, complex.Complex, complex.Complex](bases, exponents)!
println(roots.to_array()) // approximately [+i, -i]
```

For weak scalar exponents, use `pow_scalar_promoted` with the tensor as the base
or `pow_scalar_left_promoted` with the scalar as the base. Both preserve
operand order, apply scalar-aware dtype promotion, and support real or complex
values. Boolean-to-boolean power returns `int8`; negative exponents with an
integer result and conversions of 64-bit integers to floating output return
errors.

```v
import vtl

bases := vtl.from_1d[i8]([2, 3])!
integer_powers := vtl.pow_scalar_promoted[i8, i8, i16](bases, 3)!
println(integer_powers.to_array()) // [8, 27]

exponents := vtl.from_1d[i16]([-2, 3])!
fractional_powers := vtl.pow_scalar_left_promoted[f64, i16, f64](0.5, exponents)!
println(fractional_powers.to_array()) // [4.0, 0.125]
```

For NumPy's always-`f64` `float_power` behavior with a scalar, use
`float_power_scalar_promoted` or `float_power_scalar_left_promoted`. These
accept real numeric and boolean values, allow negative integer exponents, and
reject complex inputs.

## Promoted exponential and logarithm

`vtl.exp_promoted[R, T](values)` and `vtl.log_promoted[R, T](values)`, along
with `exp2_promoted`, `expm1_promoted`, `log2_promoted`, `log10_promoted`, and
`log1p_promoted`, share the promoted real-output dtype rules: f64 for f64 or
32-bit-and-wider integer inputs, and f32 otherwise. They preserve IEEE domain
results, such as `-inf` for `log(0)` and `NaN` for logarithms of negative
values. `expm1` and `log1p` retain precision near zero.

```v
import vtl

values := vtl.from_1d[i16]([0, 1])!
exponents := vtl.exp_promoted[f32, i16](values)!
logs := vtl.log_promoted[f32, i16](values)!
println(exponents.to_array())
println(logs.to_array()) // [-inf, 0.0]
```

## Promoted rounding

`rint_promoted` rounds ties to even and uses the same floating output dtype
rules as `sqrt_promoted`. `floor_promoted`, `ceil_promoted`, and
`trunc_promoted` preserve their input dtype, including booleans and integers;
integer inputs are copied without conversion through floating point.

```v
import vtl

values := vtl.from_1d[f64]([-2.5, -1.5, 1.5, 2.5])!
rounded := vtl.rint_promoted[f64, f64](values)!
floored := vtl.floor_promoted[f64, f64](values)!
println(rounded.to_array()) // [-2.0, -2.0, 2.0, 2.0]
println(floored.to_array()) // [-3.0, -2.0, 1.0, 2.0]
```

## Promoted trigonometric functions

`vtl.sin_promoted[R, T]`, `vtl.cos_promoted[R, T]`, and
`vtl.tan_promoted[R, T]` apply the trigonometric functions elementwise and use
the same promoted output dtype rules. Angles are in radians.
`degrees_promoted` and `radians_promoted` convert angle units with those same
output dtype rules.

```v
import math
import vtl

angles := vtl.from_1d[f32]([0.0, f32(math.pi / 4.0)])!
sines := vtl.sin_promoted[f32, f32](angles)!
cosines := vtl.cos_promoted[f32, f32](angles)!
tangents := vtl.tan_promoted[f32, f32](angles)!
println(sines.to_array())
println(cosines.to_array())
println(tangents.to_array())
```

The promoted inverse trigonometric APIs are `asin_promoted`, `acos_promoted`,
and `atan_promoted`; the hyperbolic counterparts are `sinh_promoted`,
`cosh_promoted`, and `tanh_promoted`. Their inverse hyperbolic counterparts
are `asinh_promoted`, `acosh_promoted`, and `atanh_promoted`. All preserve the
floating-point domain behavior of the underlying operations; the trigonometric
functions take angles in radians.

## Normalized sinc

`Tensor.sinc()` computes NumPy's normalized sinc,
`sin(pi*x)/(pi*x)`, elementwise.
It returns `1` for both positive and negative zero and NaN for NaN or either
infinity. The method accepts only f32 and f64 tensors and preserves the input
shape and dtype. Unlike NumPy, it does not accept integer tensors or promote
them to a floating dtype.

```v
import vtl

values := vtl.from_1d[f64]([0.0, 0.5, 1.0, -0.5])!
result := values.sinc()!
println(result.to_array()) // [1.0, 0.6366..., ~0.0, 0.6366...]
```

See the [sinc example](../examples/sinc/README.md) for a runnable version.

## Promoted arctangent with two arguments

`vtl.atan2_promoted[R, T, U](y, x)` broadcasts real numeric or boolean tensors
and returns the floating-point result. It returns f64 if either input is f64 or a
32-bit-or-wider integer; otherwise it returns f32. NumPy's float16 results for
boolean and 8-bit integer inputs are widened because VTL does not support
float16. Since V requires statically selected generic types, callers specify
the output and both input types; mismatches return an error:

```v
import vtl

y := vtl.from_1d[i32]([1, 0])!
x := vtl.from_1d[f64]([1.0, -1.0])!
angles := vtl.atan2_promoted[f64, i32, f64](y, x)!
println(angles.to_array()) // [0.785398..., 3.141592...]
```

Complex and string inputs are unsupported. The same-dtype
`Tensor.atan2()` method remains available for compatibility; use the promoted
function when NumPy-style integer or mixed-dtype output is needed.

## Promoted binary numeric functions

`copysign_promoted`, `heaviside_promoted`, `hypot_promoted`,
`logaddexp_promoted`, `logaddexp2_promoted`, and `nextafter_promoted` broadcast
real numeric or boolean operands and use the same floating output dtype rules
as `atan2_promoted`. The f32 `nextafter_promoted` path steps at f32 precision.
The log-add-exp variants use stable calculations for large-magnitude inputs:

```v
import math
import vtl

a := vtl.from_1d[i16]([1000, -1000])!
b := vtl.from_1d[f32]([1000.0, -1000.0])!
values := vtl.logaddexp_promoted[f32, i16, f32](a, b)!
println(values.to_array())

x := vtl.from_1d[i16]([0, 1])!
toward := vtl.from_1d[f32]([1.0, -math.inf(1)])!
steps := vtl.nextafter_promoted[f32, i16, f32](x, toward)!
println(steps.to_array())

x1 := vtl.from_1d[f32]([-1.0, 0.0, 1.0])!
x2 := vtl.from_1d[i8]([0, 2, 0])!
heaviside_result := vtl.heaviside_promoted[f32, f32, i8](x1, x2)!
println(heaviside_result.to_array())
```

## Promoted elementwise extrema

`maximum_promoted`, `minimum_promoted`, `fmax_promoted`, and `fmin_promoted`
broadcast numeric, boolean, or complex tensor pairs and use `promote_types` for
the output dtype. `maximum` and `minimum` propagate NaNs; `fmax` and `fmin`
ignore one NaN operand. Integer comparisons remain exact when promotion
produces an integer dtype; floating-point ties follow NumPy's signed-zero
behavior. Pass the expected result type explicitly; weak-scalar extrema remain
tracked in [#717](https://github.com/vlang-science/vtl/issues/717).

```v
import math
import vtl

values := vtl.from_array[i16]([1, 7, -2, 4], [2, 2])!
limits := vtl.from_1d[f32]([0.0, 5.0])!
maximum := vtl.maximum_promoted[f32, i16, f32](values, limits)!
minimum := vtl.minimum_promoted[f32, i16, f32](values, limits)!

with_nan := vtl.from_1d[f32]([math.nan(), 4.0])!
fallback := vtl.from_1d[i16]([2, 5])!
finite_maximum := vtl.fmax_promoted[f32, f32, i16](with_nan, fallback)!
println(maximum.to_array())
println(minimum.to_array())
println(finite_maximum.to_array()) // [2.0, 5.0]
```

## Promoted fmod

`fmod_promoted` applies the remainder operation whose nonzero results take the
sign of the dividend, unlike `remainder_promoted`, whose results follow the
divisor's sign. Tensor inputs broadcast and use `promote_types` for the output
dtype. Integer inputs retain exact-width arithmetic; integer zero divisors
produce zero. Floating-point inputs use `math.fmod`, preserving signed zero and
IEEE results. Boolean pairs return int8, matching NumPy; complex inputs are
unsupported.

The weak-scalar variants preserve NumPy-style promotion and operand order:

```v
import vtl

values := vtl.from_1d[f32]([-5.0, 5.0])!
divisors := vtl.from_1d[f64]([3.0, -3.0])!
mixed := vtl.fmod_promoted[f64, f32, f64](values, divisors)!
right_scalar := vtl.fmod_scalar_promoted[f32, f32, f64](values, 3.0)!
left_scalar := vtl.fmod_scalar_left_promoted[f32, f32, f64](3.0, values)!
println(mixed.to_array()) // [-2.0, 2.0]
println(right_scalar.to_array()) // [-2.0, 2.0]
println(left_scalar.to_array()) // [3.0, 3.0]
```

## Promoted scalar extrema

`maximum_scalar_promoted`, `minimum_scalar_promoted`, `fmax_scalar_promoted`,
and `fmin_scalar_promoted` apply NumPy-style extrema to a tensor and weak
scalar. The matching `*_scalar_left_promoted` forms preserve the scalar as the
left operand. Floating tensors retain their dtype; integer tensors retain their
dtype for in-range integer or boolean scalars and promote to f64 for floating
scalars. Boolean tensors with boolean scalars remain boolean, while numeric
scalars promote with the boolean dtype. Complex inputs produce complex128.
Out-of-range integer scalars and mismatched explicit output types return
errors.

`maximum` and `minimum` propagate NaNs. `fmax` and `fmin` ignore one NaN
operand, returning the left operand when both are NaN. The functions preserve
NumPy's signed-zero and operand-order behavior:

```v
import math
import vtl

values := vtl.from_1d[f32]([f32(math.nan()), -0.0, 1.5])!
maximum := vtl.maximum_scalar_promoted[f32, f32, f64](values, 0.25)!
fmaximum := vtl.fmax_scalar_left_promoted[f32, f32, f64](0.25, values)!
println(maximum.to_array()) // [NaN, 0.25, 1.5]
println(fmaximum.to_array()) // [0.25, 0.25, 1.5]
```

The output dtype is explicit because V requires statically selected generic
return types; it is checked against the inferred weak-scalar result dtype.

## Floor division

`Tensor.floor_divide()` broadcasts same-dtype real integer or floating-point
tensors and rounds the quotient toward negative infinity, unlike integer
division that truncates toward zero. `floor_divide_scalar()` applies the same
operation to a scalar while preserving the tensor's dtype:

```v
import vtl

numerators := vtl.from_1d([-3, 3])!
divisors := vtl.from_1d([2, -2])!
quotients := numerators.floor_divide(divisors)!
println(quotients.to_array()) // [-2, -2]
```

For mixed real numeric dtypes, `floor_divide_promoted` accepts the result dtype
explicitly. Weak-scalar variants preserve NumPy-style scalar promotion and
operand order:

```v
import vtl

values := vtl.from_1d[i16]([-3, 3])!
mixed := vtl.floor_divide_promoted[f32, i16, f32](values,
	vtl.from_1d[f32]([2.0])!)!
scalar_left := vtl.floor_divide_scalar_left_promoted[f64, i16, f32](-3.0,
	vtl.from_1d[i16]([2, -2])!)!
println(mixed.to_array()) // [-2.0, 1.0]
println(scalar_left.to_array()) // [-2.0, 1.0]
```

Integer zero divisors produce zero, matching NumPy's result values (VTL does
not emit NumPy's runtime warning). Floating-point zero divisors follow IEEE
behavior. Boolean and complex tensors are unsupported. Automatic result-type
selection remains part of [#717](https://github.com/vlang-science/vtl/issues/717);
V requires the promoted result type as a generic parameter. See the
[parity tracker](./NUMPY_PARITY.md#math-and-ufuncs).

## Split fractional and integral parts

`Tensor.modf()` returns `(fractional, integral)`, in the same order as
`numpy.modf`. It preserves the input shape and supports f32 and f64 tensors.

```v
import vtl

values := vtl.from_1d([1.25, -2.75, 4.0])!
fractional, integral := values.modf()!
println(fractional.to_array()) // [0.25, -0.75, 0.0]
println(integral.to_array()) // [1.0, -2.0, 4.0]
```

## Decompose and reconstruct binary values

`Tensor.frexp()` returns a floating-point mantissa and an integer exponent for
each value. `vtl.ldexp(mantissa, exponent)` scales the mantissas by the
corresponding powers of two and broadcasts the two inputs, so it can reconstruct
the original tensor:

```v
import vtl

values := vtl.from_1d[f64]([0.75, -8.0, 1e-200])!
mantissa, exponent := values.frexp()!
reconstructed := vtl.ldexp(mantissa, exponent)!
println(mantissa.to_array())
println(exponent.to_array())
println(reconstructed.to_array())
```

`vtl.frexp_promoted[R, T]` also accepts integer and boolean tensors, returning
an f64 mantissa for those inputs (f32 inputs return f32 mantissas). The
exponent tensor remains integer, and zero, infinity, NaN, and empty inputs
retain NumPy's decomposition behavior:

```v
import vtl

integers := vtl.from_1d[i16]([1, -2, 8])!
mantissa, exponent := vtl.frexp_promoted[f64, i16](integers)!
println(mantissa.to_array()) // [0.5, -0.5, 0.5]
println(exponent.to_array()) // [1, 2, 4]
```

For the same promotion behavior with fractional and integral decomposition,
use `vtl.modf_promoted[R, T]`:

```v
integers := vtl.from_1d[i16]([1, -2, 8])!
fractional, integral := vtl.modf_promoted[f64, i16](integers)!
println(fractional.to_array()) // [0.0, -0.0, 0.0]
println(integral.to_array()) // [1.0, -2.0, 8.0]
```

For scalar inputs, use `vtl.ldexp_scalar(mantissa_tensor, exponent)` or
`vtl.ldexp_scalar_left(mantissa, exponent_tensor)`. The results preserve the
mantissa's f32/f64 dtype and support empty tensors.

The mantissa keeps the input f32/f64 type. Exponents use `Tensor[int]`.
`modf` and `frexp` reject non-floating tensors; `ldexp` rejects non-floating
mantissas. All three functions preserve logical tensor order, including views.

See the [math decomposition example](../examples/math_decomposition/README.md)
and the [NumPy parity tracker](./NUMPY_PARITY.md#math-and-ufuncs).

## Stable log-domain operations and sign bits

`vtl.logaddexp(a, b)` computes `log(exp(a) + exp(b))` without overflowing
intermediate exponentials. `vtl.logaddexp2` computes the base-2 equivalent,
`log2(2^a + 2^b)`. Both accept same-type f32/f64 tensors, broadcast operands,
preserve dtype, and handle infinities and NaNs.

`Tensor.signbit()` returns a boolean tensor identifying negative floating-point
values, including negative zero and negative infinity. Signed integers are true
when negative; unsigned integers and booleans return false for every element.
`vtl.copysign(magnitude, sign)` combines the magnitude of its first f32/f64
tensor with the sign bit of its second, with standard broadcasting.
`vtl.copysign_promoted` additionally accepts mixed real numeric and boolean
inputs and applies the same NumPy-style float output promotion as
`atan2_promoted`, including negative-zero and NaN sign bits.

```v
import vtl

logits := vtl.from_1d[f64]([-1000.0, -1001.0])!
normalizer := vtl.from_1d[f64]([-1000.0])!
log_sum := vtl.logaddexp(logits, normalizer)!
signed := vtl.copysign(logits.abs(), logits)!
println(log_sum.to_array())
println(signed.to_array())
```

See the [stable log-domain example](../examples/math_log_domain/README.md) and
the [NumPy parity tracker](./NUMPY_PARITY.md#math-and-ufuncs).

## Ufunc execution arguments and methods

VTL provides callback-based unary and binary execution helpers. The `*_into`
variants require an output tensor with the exact result shape and mutate that
caller-owned tensor. Binary operations broadcast their inputs:

```v
import vtl

left := vtl.from_array([1.0, 2.0], [2, 1])!
right := vtl.from_array([10.0, 20.0, 30.0], [1, 3])!
mut output := vtl.from_array([99.0, 99.0, 99.0, 99.0, 99.0, 99.0], [2, 3])!
mask := vtl.from_array([true, false, true], [1, 3])!
vtl.ufunc_binary_into[f64](left, right, output, mask, true, fn (a f64, b f64) f64 {
	return a + b
})!
println(output.to_array()) // [11.0, 99.0, 31.0, 12.0, 99.0, 32.0]
```

With `has_where: true`, the boolean mask must broadcast to—but not expand—the
result shape; masked-out elements retain the values already in `output`.
Operands and output share the same static element type. There is no `casting=`
mode. Both into paths snapshot calculated values before writing, so aliased or
overlapping views do not change later input reads.

`ufunc_reduce` and `ufunc_accumulate` operate in logical flat row-major order;
the axis variants preserve the corresponding axis semantics. All reduction and
accumulate helpers require an explicit identity. `ufunc_reduceat` and
`ufunc_outer` also use flattened logical values. `ufunc_at` mutates flattened
positions sequentially, so repeated indices observe earlier updates in the
same call.

See the [ufunc execution capability table](./NUMPY_PARITY.md#ufunc-execution-protocol)
for empty-input behavior and unsupported NumPy protocols.
