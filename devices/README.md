# Device model

`vtl.devices` is a small, backend-independent device model for
[#732](https://github.com/vlang/vtl/issues/732). Element type remains a
generic tensor parameter; this module only names backend families and their
ordinals.

```v
device := devices.parse('cuda:0')!
if device.compiled() {
	device.ensure_available()!
}
println(device.name())
```

- `parse` accepts `cpu`, `cuda`, `vulkan`, `opencl`, and optional `:N` indices.
  CPU may not carry an index; other families default to index 0.
- `name()` preserves whether the index was explicit.
- `compiled()` is a build-capability check: CPU is always true; accelerators
  depend on `cuda`, `vulkan`, or `opencl` build flags.
- `ensure_available()` converts a missing backend into an explicit error. It
  does not probe hardware; backend APIs still do that.
- `candidates()` lists the families for capability discovery.

This is the naming and capability layer only. Transfer semantics, mixed
precision, and per-operation device dispatch remain tracked in #732.

Run the focused tests with:

```sh
v test tests/devices/devices_test.v
```
