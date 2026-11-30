module graph

import vtl.autograd
import vtl.nn.types

struct PlanLayer[T] {
	plan &Plan[T]
}

fn plan_layer_output_shape[T](layer voidptr) []int {
	return unsafe { (&PlanLayer[T](layer)).plan.input_shape.clone() }
}

fn plan_layer_variables[T](layer voidptr) []voidptr {
	_ = layer
	return []voidptr{}
}

fn plan_layer_forward[T](layer voidptr, input voidptr) !voidptr {
	wrapper := unsafe { &PlanLayer[T](layer) }
	variable := unsafe { &autograd.Variable[T](input) }
	result := wrapper.plan.forward_variable(variable)!
	return voidptr(result)
}

// plan_layer wraps a plan as a vtl.nn layer so fused plans can be placed in a
// Sequential alongside ordinary layers. The wrapper owns no parameters; the
// plan is inference-only, matching forward_variable.
pub fn plan_layer[T](plan &Plan[T]) types.Layer[T] {
	wrapper := &PlanLayer[T]{ plan: plan }
	return types.layer[T](voidptr(wrapper), plan_layer_output_shape[T], plan_layer_variables[T],
		plan_layer_forward[T])
}
