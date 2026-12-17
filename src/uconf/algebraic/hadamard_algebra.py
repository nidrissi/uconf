"""Hadamard-product algebra wrapper.

Given a ``P``-algebra ``A`` and a ``Q``-algebra ``B``, this module builds the
canonical ``(P ⊙ Q)``-algebra structure on ``A ⊗ B`` where ``⊙`` denotes the
Hadamard product of operads.

For homogeneous pure tensors, the action is::

    (p ⊗ q) · ((a_1 ⊗ b_1), ..., (a_n ⊗ b_n))
      = ε · (p·(a_1,...,a_n)) ⊗ (q·(b_1,...,b_n)),

where ``ε`` is the Koszul sign from the graded interchange::

    p ⊗ q ⊗ a_1 ⊗ b_1 ⊗ … ⊗ a_n ⊗ b_n
    ↦ p ⊗ a_1 ⊗ … ⊗ a_n ⊗ q ⊗ b_1 ⊗ … ⊗ b_n:

    ε = (-1)^{ |q| Σ_i |a_i|  +  Σ_{i<j} |b_i| · |a_j| }.

The differential on ``A ⊗ B`` is the tensor one::

    d(a ⊗ b) = da ⊗ b + (-1)^|a| a ⊗ db.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from sage.all import cached_method, tensor

from uconf.algebraic.algebra import OperadAlgebra
from uconf.algebraic.tree_module import (
    _inner_weight_on_key,
    _module_basis_keys_in_degree,
    _module_basis_keys_in_weight_and_degree,
)
from uconf.core.signs import get_on_basis, sign_from_exponent
from uconf.wrappers.hadamard_operad import HadamardProduct

type _BasisAction = Callable[[tuple, tuple], Iterable[tuple[Any, Any]]]


class HadamardTensorAlgebra(OperadAlgebra):
    """The canonical ``(P ⊙ Q)``-algebra on ``A ⊗ B``.

    Args:
        left_algebra: A ``P``-algebra wrapper.
        right_algebra: A ``Q``-algebra wrapper.

    """

    def __init__(self, left_algebra: OperadAlgebra, right_algebra: OperadAlgebra):
        left_ring = left_algebra.module.base_ring()
        right_ring = right_algebra.module.base_ring()
        if left_ring != right_ring:
            raise TypeError("Both algebra modules must have the same base ring.")

        hadamard_operad = HadamardProduct(
            left_algebra.operad,
            right_algebra.operad,
        )

        self.left_algebra = left_algebra
        self.right_algebra = right_algebra
        self.left_module = left_algebra.module
        self.right_module = right_algebra.module

        super().__init__(
            module=tensor([self.left_module, self.right_module]),
            operad=hadamard_operad,
            structure_map=self._act_impl,
        )

        self.module.basis_iter = self.basis_iter
        self.module.boundary = self._tensor_boundary_morphism()
        # Connectivity is additive for tensor products: deg(a⊗b) = deg(a) + deg(b),
        # so min(deg(a⊗b)) = min(deg(a)) + min(deg(b)).
        self.module.connectivity = int(getattr(self.left_module, "connectivity", 0)) + int(
            getattr(self.right_module, "connectivity", 0)
        )
        self.module.degree_on_basis = lambda key: (
            self.left_module.degree_on_basis(key[0]) + self.right_module.degree_on_basis(key[1])
        )
        # Weight API: additive over tensor factors.
        self.module.basis_weight_iter = self.basis_weight_iter
        self.module.graded_basis_by_weight = self.graded_basis_by_weight
        self.module._weight_on_basis = lambda key: (
            _inner_weight_on_key(self.left_module, key[0])
            + _inner_weight_on_key(self.right_module, key[1])
        )

    @cached_method
    def _act_on_basis_tuple(self, had_basis: tuple, tensor_basis_tuple: tuple):
        """Return the Hadamard action on basis tensor keys.

        ``tensor_basis_tuple`` stores raw tensor-module basis keys
        ``((left_key, right_key), ...)`` rather than module elements so callers
        can stay on the cached basis fast path.
        """
        left_basis, right_basis = had_basis
        arity = len(tensor_basis_tuple)
        base_ring = self.module.base_ring()
        left_operad_parent = self.left_algebra.operad(arity, base_ring)
        right_operad_parent = self.right_algebra.operad(arity, base_ring)

        left_op = left_operad_parent.term(left_basis)
        right_op = right_operad_parent.term(right_basis)
        right_op_deg = right_operad_parent.degree_on_basis(right_basis)

        left_keys = []
        right_keys = []
        left_degs = []
        right_degs = []
        left_deg = self.left_module.degree_on_basis
        right_deg = self.right_module.degree_on_basis

        for tensor_basis in tensor_basis_tuple:
            left_key, right_key = tensor_basis
            left_keys.append(left_key)
            right_keys.append(right_key)
            left_degs.append(left_deg(left_key))
            right_degs.append(right_deg(right_key))

        sign_exponent = right_op_deg * sum(left_degs)
        for i, right_degree in enumerate(right_degs):
            for left_degree in left_degs[i + 1 :]:
                sign_exponent += right_degree * left_degree
        koszul_sign = sign_from_exponent(sign_exponent)

        left_fast: _BasisAction | None = getattr(self.left_algebra, "_act_on_basis_inputs", None)
        if callable(left_fast):
            left_value = left_fast(tuple(left_op), tuple(left_keys))
        else:
            left_value = self.left_algebra.act(
                left_op, [self.left_module.term(key) for key in left_keys]
            )

        right_fast: _BasisAction | None = getattr(self.right_algebra, "_act_on_basis_inputs", None)
        if callable(right_fast):
            right_value = right_fast(tuple(right_op), tuple(right_keys))
        else:
            right_value = self.right_algebra.act(
                right_op,
                [self.right_module.term(key) for key in right_keys],
            )

        result_dict: dict = {}
        R = base_ring
        zero = R.zero()
        for left_out_basis, left_out_coeff in left_value:
            for right_out_basis, right_out_coeff in right_value:
                combined_key = (left_out_basis, right_out_basis)
                combined_coeff = R(koszul_sign * left_out_coeff * right_out_coeff)
                result_dict[combined_key] = result_dict.get(combined_key, zero) + combined_coeff

        return self.module._from_dict(result_dict, remove_zeros=True)

    @cached_method
    def _act_on_basis_inputs(self, p_terms: tuple, tensor_basis_tuple: tuple):
        """Apply the Hadamard action to basis inputs and cache the result."""
        R = self.module.base_ring()
        zero = R.zero()
        result_dict: dict = {}
        for had_basis, had_coeff in p_terms:
            basis_result = self._act_on_basis_tuple(had_basis, tensor_basis_tuple)
            for out_key, out_coeff in basis_result:
                combined = R(had_coeff * out_coeff)
                result_dict[out_key] = result_dict.get(out_key, zero) + combined
        return self.module._from_dict(result_dict, remove_zeros=True)

    def _act_impl(self, p_element, algebra_elements):
        if p_element.parent().factory is not self.operad:
            raise TypeError("p_element must belong to this Hadamard operad.")

        if p_element.parent().base_ring() != self.module.base_ring():
            raise TypeError("Operad element and algebra module must share base ring.")

        tensor_args = [self.module(a) for a in algebra_elements]
        for a in tensor_args:
            if a.parent() != self.module:
                raise TypeError("All algebra elements must lie in the tensor module.")

        # Pre-expand tensor_args into (basis_key, coeff) lists to avoid repeated iteration
        arg_expansions = [list(arg) for arg in tensor_args]

        # Accumulate results as {basis_key: coeff} dict for efficient addition,
        # avoiding repeated Sage element construction overhead.
        result_dict: dict = {}
        R = self.module.base_ring()

        for had_basis, had_coeff in p_element:
            for selected_terms in itertools.product(*arg_expansions):
                scalar = had_coeff
                for tensor_basis, tensor_coeff in selected_terms:
                    scalar *= tensor_coeff

                if scalar == 0:
                    continue

                basis_result = self._act_on_basis_tuple(
                    had_basis,
                    tuple(tensor_basis for tensor_basis, _ in selected_terms),
                )
                for out_key, out_coeff in basis_result:
                    combined_coeff = R(scalar * out_coeff)
                    if out_key in result_dict:
                        result_dict[out_key] += combined_coeff
                    else:
                        result_dict[out_key] = combined_coeff

        # Build result directly from dict, bypassing the
        # dict→items→dict round-trip of sum_of_terms(distinct=True).
        return self.module._from_dict(result_dict, remove_zeros=True)

    def basis_iter(self, d: int) -> Iterator:
        """Iterate over basis elements of degree *d*.

        Yields all ``(left_key, right_key)`` tensor-module basis elements with
        ``deg_A(left_key) + deg_B(right_key) = d``.  Both factors are
        enumerated via :func:`_module_basis_keys_in_degree`.

        Args:
            d: Homological degree to enumerate.

        Yields:
            Elements of the tensor module ``A ⊗ B`` with degree ``d``.
        """
        left_mod = self.left_module
        right_mod = self.right_module

        # TODO right now, most modules don't have a notion of connectivity, so we start from 0!
        min_d_left = left_mod.connectivity
        min_d_right = right_mod.connectivity
        max_d_left = d - min_d_right
        if max_d_left < min_d_left:
            return

        for d_left in range(min_d_left, max_d_left + 1):
            d_right = d - d_left
            left_keys = list(_module_basis_keys_in_degree(left_mod, d_left))
            if not left_keys:
                continue
            right_keys = list(_module_basis_keys_in_degree(right_mod, d_right))
            if not right_keys:
                continue
            for left_key in left_keys:
                for right_key in right_keys:
                    yield tensor((self.left_module(left_key), self.right_module(right_key)))

    def basis_weight_iter(self, d: int, w: int) -> Iterator:
        """Iterate over basis elements of degree ``d`` and weight ``w``.

        Yields all ``(left_key, right_key)`` tensor-module basis elements
        where ``deg(left) + deg(right) = d`` and
        ``weight(left) + weight(right) = w``.  Weights are obtained via
        :func:`_module_basis_keys_in_weight_and_degree` on each factor.

        Args:
            d: Homological degree.
            w: Weight to enumerate.

        Yields:
            Elements of the tensor module ``A ⊗ B`` with degree ``d`` and
            weight ``w``.
        """
        left_mod = self.left_module
        right_mod = self.right_module

        min_d_left = left_mod.connectivity
        min_d_right = right_mod.connectivity

        for w_left in range(w + 1):
            w_right = w - w_left
            max_d_left = d - min_d_right
            if max_d_left < min_d_left:
                continue
            for d_left in range(min_d_left, max_d_left + 1):
                d_right = d - d_left
                left_keys = list(_module_basis_keys_in_weight_and_degree(left_mod, d_left, w_left))
                if not left_keys:
                    continue
                right_keys = list(
                    _module_basis_keys_in_weight_and_degree(right_mod, d_right, w_right)
                )
                if not right_keys:
                    continue
                for left_key in left_keys:
                    for right_key in right_keys:
                        yield tensor((self.left_module(left_key), self.right_module(right_key)))

    @cached_method
    def graded_basis_by_weight(self, d: int, w: int):
        """Family of basis elements of degree ``d`` and weight ``w``."""
        from sage.all import Family

        return Family(self.basis_weight_iter(d, w))

    def _tensor_boundary_morphism(self):
        """Build a module morphism for the tensor differential on the module.

        This allows the tensor module's ``boundary`` to work as a proper Sage
        module morphism when called by external code (e.g.
        :class:`~uconf.algebraic.tree_module.TreeModule`).
        """
        return self.module.module_morphism(
            on_basis=self._boundary_on_tensor_basis, codomain=self.module
        )

    def _boundary_on_tensor_basis(self, basis_key):
        """Tensor differential on a single basis key ``(left_key, right_key)``."""
        left_basis, right_basis = basis_key

        left_degree = self.left_module.degree_on_basis(left_basis)
        sign = -1 if left_degree % 2 else 1

        # Bypass morphism overhead for boundaries: try on_basis directly
        left_bdry_fn = get_on_basis(self.left_algebra.module.boundary)
        right_bdry_fn = get_on_basis(self.right_algebra.module.boundary)

        if left_bdry_fn is not None:
            left_boundary = left_bdry_fn(left_basis)
        else:
            left_boundary = self.left_algebra.boundary(self.left_module(left_basis))
        if right_bdry_fn is not None:
            right_boundary = right_bdry_fn(right_basis)
        else:
            right_boundary = self.right_algebra.boundary(self.right_module(right_basis))

        # Use sum_of_terms with dict accumulation to avoid repeated tensor() overhead
        result_dict: dict = {}
        R = self.module.base_ring()
        for new_left_basis, left_coeff in left_boundary:
            key = (new_left_basis, right_basis)
            coeff = R(left_coeff)
            if key in result_dict:
                result_dict[key] += coeff
            else:
                result_dict[key] = coeff
        for new_right_basis, right_coeff in right_boundary:
            key = (left_basis, new_right_basis)
            coeff = R(sign * right_coeff)
            if key in result_dict:
                result_dict[key] += coeff
            else:
                result_dict[key] = coeff
        return self.module._from_dict(result_dict, remove_zeros=True)

    def boundary(self, a):
        """Tensor differential induced from the two dg-module differentials."""
        x = self.module(a)
        result_dict: dict = {}
        R = self.module.base_ring()

        # Resolve boundary functions once
        left_bdry_fn = get_on_basis(self.left_algebra.module.boundary)
        right_bdry_fn = get_on_basis(self.right_algebra.module.boundary)

        for basis, coeff in x:
            left_basis, right_basis = basis

            left_degree = self.left_module.degree_on_basis(left_basis)
            sign = -1 if left_degree % 2 else 1

            if left_bdry_fn is not None:
                left_boundary = left_bdry_fn(left_basis)
            else:
                left_boundary = self.left_algebra.boundary(self.left_module(left_basis))
            if right_bdry_fn is not None:
                right_boundary = right_bdry_fn(right_basis)
            else:
                right_boundary = self.right_algebra.boundary(self.right_module(right_basis))

            for new_left_basis, left_coeff in left_boundary:
                key = (new_left_basis, right_basis)
                c = R(coeff * left_coeff)
                if key in result_dict:
                    result_dict[key] += c
                else:
                    result_dict[key] = c
            for new_right_basis, right_coeff in right_boundary:
                key = (left_basis, new_right_basis)
                c = R(coeff * sign * right_coeff)
                if key in result_dict:
                    result_dict[key] += c
                else:
                    result_dict[key] = c

        return self.module._from_dict(result_dict, remove_zeros=True)
