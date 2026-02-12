


# evaluate the parent and store it into a single temporarly cache.
# this is enough for lazy evaluation that evaluates children in sequence.

def lazy(evaluator):
    cache_node = None
    cache_result = None
    def fn(node):
        nonlocal cache_node, cache_result
        if node.parent is None:
            node_to_compute = node
        else:
            node_to_compute = node.parent

        if node_to_compute is cache_node:
            return cache_result
        else:
            cache_node = node_to_compute
            cache_result = evaluator(node_to_compute)
            return cache_result
    if hasattr(evaluator, "rng"):
        fn.rng = evaluator.rng
    return fn


def preferred_op(evaluator):
    def fn(node):
        return evaluator.calc_h_with_plan(node)
    if hasattr(evaluator, "rng"):
        fn.rng = evaluator.rng
    return fn
