from typing import Any

from sage.all import cached_method

from uconf.algebraic.algebra import OperadAlgebra
from uconf.core.morphism import OperadMorphism


class PullbackAlgebra(OperadAlgebra):
    """Pull back an algebra along an operad morphism.

    Given a ``Q``-algebra ``algebra`` and a morphism ``f: P → Q``,
    the pullback is the ``P``-algebra with the same underlying module
    and structure map ``γ^P(p; a_1,…,a_n) = γ^Q(f(p); a_1,…,a_n)``.

    Parameters
    ----------
    morphism : OperadMorphism
        A morphism ``f: P → Q``.
    algebra : OperadAlgebra
        A ``Q``-algebra.
    """

    def __init__(self, morphism: OperadMorphism, algebra: Any):
        super().__init__(algebra.module, morphism.source, self._act_impl)
        self.morphism = morphism
        self.algebra = algebra
        # The parent distinguishes arities and base rings. For example, Com(n)
        # uses the same basis key () in every positive arity.
        self._morphism_cache: dict = {}

    @cached_method
    def _act_on_basis_inputs(self, p_terms: tuple, algebra_input_keys: tuple):
        """Apply the pullback action to basis inputs and cache the result."""
        if not p_terms:
            return self.module.zero()
        parent = self.operad(len(algebra_input_keys), self.module.base_ring())
        cache_key = (parent, p_terms)
        q_element = self._morphism_cache.get(cache_key)
        if q_element is None:
            p_element = parent._from_dict(dict(p_terms), remove_zeros=True)
            q_element = self.morphism(p_element)
            self._morphism_cache[cache_key] = q_element
        act_on_basis_inputs = getattr(self.algebra, "_act_on_basis_inputs", None)
        if callable(act_on_basis_inputs):
            return act_on_basis_inputs(tuple(q_element), tuple(algebra_input_keys))
        return self.algebra.act(q_element, [self.module.term(key) for key in algebra_input_keys])

    def _act_impl(self, p_element: Any, algebra_elements: Any) -> Any:
        """Apply the pullback structure map ``γ^Q(f(p); a_1, …, a_n)``."""
        if not p_element:
            return self.module.zero()
        cache_key = (p_element.parent(), tuple(p_element))
        q_element = self._morphism_cache.get(cache_key)
        if q_element is None:
            q_element = self.morphism(p_element)
            self._morphism_cache[cache_key] = q_element
        return self.algebra.act(q_element, algebra_elements)

    def boundary(self, a: Any) -> Any:
        """Apply the differential of the underlying module."""
        return self.algebra.boundary(a)
