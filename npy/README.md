# `vtl.npy`

Typed NumPy `.npy` array reader and writer. Its dtype descriptor policy lives
in [`descriptor.v`](descriptor.v), next to the parser that uses it — there is no
separate top-level dtype namespace. Tensor element types remain the root
[`vtl.DType`](../dtype.v) model; this module only classifies the `descr` strings
found in `.npy` headers; see
[#747](https://github.com/vlang-science/vtl/issues/747). VTL tensors stay homogeneous
and numeric; heterogeneous table/record data belongs in a companion package.

## Descriptor policy

`parse_descriptor_policy` recognizes these families so diagnostics can name
them instead of reporting a generic parse failure:

- **Supported:** `boolean`, `integer`, `unsigned`, `float`, `complex`, with
  widths `b1`, `i1/i2/i4/i8`, `u1/u2/u4/u8`, `f4/f8`, and `c16`.
- **Excluded:** `S` fixed-width bytes, `U` fixed-width unicode strings,
  `M` datetime and `m` timedelta (width 8 with a unit such as `ns`/`us`/`ms`),
  `O` object, and `V` structured/void records.

`Descriptor.ensure_supported()` rejects excluded families with the family name
and a pointer to the companion-table/array boundary; no value is silently
coerced into a number. Datetime/timedelta descriptors must end at the closing
unit bracket, and `|` byte order is only valid for single-byte numeric widths.
The `.npy` reader applies the policy to every non-numeric descriptor and to
list-form structured descriptors before reading values.

```v ignore
descriptor := npy.parse_descriptor_policy('<U3')!
descriptor.ensure_supported() or {
	println(err.msg()) // names the unicode string family and the boundary
}
```

Run the focused tests with:

```sh
v test npy/descriptor_test.v
v test npy/npy_test.v
```

Construction, indexing, comparison, selection, and serialization of supported
non-numeric types remain out of scope and tracked in #747.
