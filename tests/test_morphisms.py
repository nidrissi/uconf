"""Tests for operad morphisms, pullback algebras, and the E-comodule morphism.

Covers:
- :class:`uconf.core.morphism.OperadMorphism`
- :class:`uconf.core.morphism.PullbackAlgebra`
- ``ass_to_com`` (augmentation Ass → Com)
- ``lie_to_ass`` (PBW inclusion Lie → Ass)
- ``make_e_comodule_morphism`` (Δ: Ω(C) → E ⊗ Ω(C))
"""

import pytest
from sage.all import QQ, SymmetricGroup

from uconf import (
    Associative,
    BarConstruction,
    BarrattEccles,
    CobarConstruction,
    Commutative,
    HadamardProduct,
    Lie,
    OperadAlgebra,
    OperadMorphism,
    ass_to_com,
    lie_to_ass,
    make_e_comodule_morphism,
)
from uconf.algebraic.pullback_algebra import PullbackAlgebra
from uconf.core.trees import RootedTree


def _as_dict(x):
    return {basis: coeff for basis, coeff in x}


# ===========================================================================
# ass_to_com tests
# ===========================================================================


class TestAssToComMorphism:
    """Tests for the augmentation morphism Ass → Com."""

    def test_unit_preservation(self):
        """f(id_Ass) = id_Com."""
        unit_ass = Associative.unit(QQ)
        result = ass_to_com(unit_ass)
        unit_com = Commutative.unit(QQ)
        assert _as_dict(result) == _as_dict(unit_com)

    def test_on_identity_permutation(self):
        """f((1,2,3)) = () in Com(3)."""
        x = Associative(3, QQ)((1, 2, 3))
        result = ass_to_com(x)
        expected = Commutative(3, QQ)(())
        assert _as_dict(result) == _as_dict(expected)

    def test_on_transposition(self):
        """f((2,1)) = () in Com(2)."""
        x = Associative(2, QQ)((2, 1))
        result = ass_to_com(x)
        expected = Commutative(2, QQ)(())
        assert _as_dict(result) == _as_dict(expected)

    @pytest.mark.parametrize("n", [2, 3, 4])
    def test_equivariance(self, n):
        """f(x·σ) = f(x)·σ for Ass → Com (Com action is trivial)."""
        x = Associative(n, QQ)(tuple(range(1, n + 1)))
        S_n = SymmetricGroup(n)
        for sigma in S_n:
            perm_list = list(sigma.tuple())
            fx = ass_to_com(x.permute(perm_list))
            fperm = ass_to_com(x).permute(perm_list)
            assert _as_dict(fx) == _as_dict(fperm)

    @pytest.mark.parametrize("n", [2, 3])
    def test_compose_compatibility(self, n):
        """f(x ∘_i y) = f(x) ∘_i f(y) for all valid i."""
        x = Associative(n, QQ)(tuple(range(1, n + 1)))
        y = Associative(2, QQ)((1, 2))
        for i in range(1, n + 1):
            composed = Associative.compose(x, i, y)
            lhs = ass_to_com(composed)
            rhs = Commutative.compose(ass_to_com(x), i, ass_to_com(y))
            assert _as_dict(lhs) == _as_dict(rhs)

    def test_chain_map(self):
        """f(∂x) = ∂f(x) — trivial since both differentials are zero."""
        x = Associative(3, QQ)((2, 1, 3))
        assert _as_dict(ass_to_com(x.boundary())) == _as_dict(ass_to_com(x).boundary())

    def test_on_zero(self):
        """f(0) = 0."""
        zero = Associative(2, QQ).zero()
        result = ass_to_com(zero)
        assert not result  # zero element is falsy

    def test_on_linear_combination(self):
        """f is linear: f(a·x + b·y) = a·f(x) + b·f(y)."""
        A2 = Associative(2, QQ)
        x = A2((1, 2))
        y = A2((2, 1))
        combo = 3 * x + 5 * y
        result = ass_to_com(combo)
        expected = 8 * Commutative(2, QQ)(())
        assert _as_dict(result) == _as_dict(expected)


# ===========================================================================
# lie_to_ass tests
# ===========================================================================


class TestLieToAssMorphism:
    """Tests for the PBW inclusion Lie → Ass."""

    def test_unit_preservation(self):
        """f(id_Lie) = id_Ass."""
        unit_lie = Lie.unit(QQ)
        result = lie_to_ass(unit_lie)
        unit_ass = Associative.unit(QQ)
        assert _as_dict(result) == _as_dict(unit_ass)

    def test_bracket_to_commutator(self):
        """[x1, x2] maps to (1,2) - (2,1)."""
        bracket = Lie(2, QQ)((1,))
        result = lie_to_ass(bracket)
        A2 = Associative(2, QQ)
        expected = A2((1, 2)) - A2((2, 1))
        assert _as_dict(result) == _as_dict(expected)

    @pytest.mark.parametrize("n", [2, 3])
    def test_equivariance(self, n):
        """f(x·σ) = f(x)·σ for Lie → Ass."""
        L = Lie(n, QQ)
        basis = list(L.basis_iter(0))
        if not basis:
            return
        x = basis[0]
        S_n = SymmetricGroup(n)
        for sigma in S_n:
            perm_list = list(sigma.tuple())
            lhs = lie_to_ass(x.permute(perm_list))
            rhs = lie_to_ass(x).permute(perm_list)
            assert _as_dict(lhs) == _as_dict(rhs), f"Equivariance failed for sigma={perm_list}"

    @pytest.mark.parametrize("i", [1, 2])
    def test_compose_compatibility(self, i):
        """f(x ∘_i y) = f(x) ∘_i f(y) for the Lie bracket."""
        x = Lie(2, QQ)((1,))
        y = Lie(2, QQ)((1,))
        composed = Lie.compose(x, i, y)
        lhs = lie_to_ass(composed)
        rhs = Associative.compose(lie_to_ass(x), i, lie_to_ass(y))
        assert _as_dict(lhs) == _as_dict(rhs)

    def test_chain_map(self):
        """f(∂x) = ∂f(x) — both differentials are zero."""
        x = Lie(3, QQ)((1, 2))
        assert _as_dict(lie_to_ass(x.boundary())) == _as_dict(lie_to_ass(x).boundary())

    def test_on_zero(self):
        """f(0) = 0."""
        zero = Lie(2, QQ).zero()
        result = lie_to_ass(zero)
        assert not result

    def test_arity3_bracket(self):
        """[x1, [x2, x3]] maps to correct commutator expansion."""
        x = Lie(3, QQ)((1, 2))
        result = lie_to_ass(x)
        A3 = Associative(3, QQ)
        # [x1, [x2, x3]] = x1*x2*x3 - x1*x3*x2 - x2*x3*x1 + x3*x2*x1
        expected = A3((1, 2, 3)) - A3((1, 3, 2)) - A3((2, 3, 1)) + A3((3, 2, 1))
        assert _as_dict(result) == _as_dict(expected)


# ===========================================================================
# Composition of morphisms: Lie → Ass → Com
# ===========================================================================


class TestComposedMorphism:
    """Test composition of Lie → Ass → Com."""

    def test_composed_on_bracket(self):
        """Lie bracket maps to zero via Lie → Ass → Com."""
        bracket = Lie(2, QQ)((1,))
        # [x1,x2] -> (1,2)-(2,1) -> 1*()-1*() = 0
        result = ass_to_com(lie_to_ass(bracket))
        assert not result

    def test_composed_unit(self):
        """Unit is preserved through composition."""
        result = ass_to_com(lie_to_ass(Lie.unit(QQ)))
        assert _as_dict(result) == _as_dict(Commutative.unit(QQ))

    def test_composed_arity3(self):
        """All Lie basis elements in arity 3 map to zero in Com."""
        L3 = Lie(3, QQ)
        for elem in L3.basis_iter(0):
            result = ass_to_com(lie_to_ass(elem))
            assert not result


# ===========================================================================
# PullbackAlgebra tests
# ===========================================================================


class TestPullbackAlgebra:
    """Tests for the pullback algebra construction."""

    @pytest.fixture
    def trivial_com_algebra(self):
        """Build a trivial Com-algebra on the 1-dim module k."""
        module = Commutative(1, QQ)

        def structure_map(p_element, algebra_elements):
            result = module.zero()
            for _, p_coeff in p_element:
                coeff = p_coeff
                for a in algebra_elements:
                    for _, a_coeff in a:
                        coeff *= a_coeff
                result += coeff * module(())
            return result

        return OperadAlgebra(module, Commutative, structure_map)

    def test_pullback_ass_to_com(self, trivial_com_algebra):
        """Pull back a Com-algebra along Ass → Com to get an Ass-algebra."""
        ass_alg = PullbackAlgebra(ass_to_com, trivial_com_algebra)
        assert ass_alg.operad is Associative

        # Act with an Ass(2) element
        mu = Associative(2, QQ)((1, 2))
        a = trivial_com_algebra.module(())
        result = ass_alg.act(mu, [a, a])
        assert _as_dict(result) == _as_dict(a)

    def test_pullback_lie_via_ass_to_com(self, trivial_com_algebra):
        """Pull back a Com-algebra along Lie → Ass → Com gives zero bracket."""
        # Compose the morphisms: make a Lie-algebra from the Ass-algebra
        composed = OperadMorphism(
            Lie,
            Commutative,
            lambda elem: ass_to_com(lie_to_ass(elem)),
        )
        lie_alg = PullbackAlgebra(composed, trivial_com_algebra)

        # The Lie bracket [a, a] should be zero
        bracket = Lie(2, QQ)((1,))
        a = trivial_com_algebra.module(())
        result = lie_alg.act(bracket, [a, a])
        assert not result

    def test_pullback_unit_axiom(self, trivial_com_algebra):
        """Pullback preserves unit axiom: γ_P(id; a) = a."""
        ass_alg = PullbackAlgebra(ass_to_com, trivial_com_algebra)
        a = trivial_com_algebra.module(())
        unit = Associative.unit(QQ)
        result = ass_alg.act(unit, [a])
        assert _as_dict(result) == _as_dict(a)

    def test_pullback_boundary(self, trivial_com_algebra):
        """Pullback boundary delegates to algebra boundary."""
        ass_alg = PullbackAlgebra(ass_to_com, trivial_com_algebra)
        a = trivial_com_algebra.module(())
        result = ass_alg.boundary(a)
        assert not result

    def test_pullback_cache_distinguishes_arities(self, trivial_com_algebra):
        """Com(n) has identical term tuples in all positive arities."""
        calls = []

        def identity(p):
            calls.append(p.arity())
            return p

        pullback = PullbackAlgebra(
            OperadMorphism(Commutative, Commutative, identity), trivial_com_algebra
        )
        a = trivial_com_algebra.module(())
        for n in (2, 3):
            p = Commutative(n, QQ)(())
            assert pullback.act(p, [a] * n) == a
            assert pullback._act_on_basis_inputs(tuple(p), ((),) * n) == a
        assert calls == [2, 3]

    def test_pullback_basis_action_cache_reuses_morphism_and_action(self):
        """Repeated basis-input actions should hit the pullback cache."""
        counts = {"morphism": 0, "action": 0}
        module = Commutative(1, QQ)

        def counted_structure_map(p_element, algebra_elements):
            counts["action"] += 1
            result = module.zero()
            for _, p_coeff in p_element:
                coeff = p_coeff
                for a in algebra_elements:
                    for _, a_coeff in a:
                        coeff *= a_coeff
                result += coeff * module(())
            return result

        counted_algebra = OperadAlgebra(module, Commutative, counted_structure_map)

        def counted_ass_to_com(elem):
            counts["morphism"] += 1
            return ass_to_com(elem)

        ass_alg = PullbackAlgebra(
            OperadMorphism(Associative, Commutative, counted_ass_to_com),
            counted_algebra,
        )
        mu = Associative(2, QQ)((1, 2))

        first = ass_alg._act_on_basis_inputs(tuple(mu), ((), ()))
        second = ass_alg._act_on_basis_inputs(tuple(mu), ((), ()))
        third = ass_alg._act_on_basis_inputs(tuple(Associative.unit(QQ)), ((),))

        assert _as_dict(first) == _as_dict(module(()))
        assert _as_dict(second) == _as_dict(first)
        assert _as_dict(third) == _as_dict(module(()))
        assert counts == {"morphism": 2, "action": 2}


# ===========================================================================
# E-comodule morphism tests
# ===========================================================================


class TestEComoduleMorphism:
    """Tests for the operad morphism Δ: Ω(C) → E ⊗ Ω(C)."""

    def _setup(self, n=2):
        """Return (cobar_factory, target_factory, Delta, cobar_n, target_n)."""
        HLE = HadamardProduct(Lie, BarrattEccles)
        BH = BarConstruction(HLE)
        OBH = CobarConstruction(BH)
        Delta = make_e_comodule_morphism(BH)
        OBHn = OBH(n, QQ)
        target = HadamardProduct(BarrattEccles, OBH)
        target_n = target(n, QQ)
        return OBH, target, Delta, OBHn, target_n

    def test_unit_preservation(self):
        """Δ(unit) = unit of E ⊗ Ω(C)."""
        HLE = HadamardProduct(Lie, BarrattEccles)
        BH = BarConstruction(HLE)
        OBH = CobarConstruction(BH)
        Delta = make_e_comodule_morphism(BH)
        target = HadamardProduct(BarrattEccles, OBH)

        unit_cobar = OBH.unit(QQ)
        result = Delta(unit_cobar)
        unit_target = target.unit(QQ)
        assert _as_dict(result) == _as_dict(unit_target)

    def test_output_is_hadamard_element(self):
        """Δ(x) is an element of HadamardProduct(BE, Ω(C))(n)."""
        _OBH, _target, Delta, OBHn, target_n = self._setup(n=2)

        # Find a degree-1 generator
        BH = BarConstruction(HadamardProduct(Lie, BarrattEccles))
        BH2 = BH(2, QQ)
        for elem in BH2.planar_basis_iter(1):
            tree_key = next(iter(elem.support()))
            cobar_tree = RootedTree(tree_key, *range(1, 3))
            cobar_elem = OBHn(cobar_tree)
            result = Delta(cobar_elem)
            assert result.parent() == target_n or result.parent().arity() == 2
            break

    def test_on_zero(self):
        """Δ(0) = 0."""
        _OBH, _target, Delta, OBHn, _target_n = self._setup(n=2)
        result = Delta(OBHn.zero())
        assert not result

    def test_generator_matches_e_comodule_on_generator(self):
        """On generators, Δ agrees with e_comodule_on_generator."""
        from uconf.morphisms.e_comodule_morphism import e_comodule_on_generator

        HLE = HadamardProduct(Lie, BarrattEccles)
        BH = BarConstruction(HLE)
        OBH = CobarConstruction(BH)
        Delta = make_e_comodule_morphism(BH)

        BH2 = BH(2, QQ)
        OBH2 = OBH(2, QQ)
        planar_elems = list(BH2.planar_basis_iter(1))
        assert len(planar_elems) > 0

        for elem in planar_elems[:2]:
            dec_key = next(iter(elem.support()))
            # Build single-vertex cobar tree
            cobar_tree = RootedTree(dec_key, *range(1, 3))
            cobar_elem = OBH2(cobar_tree)

            # e_comodule_on_generator returns E(n) ⊗ C(n) (cooperad level).
            # Embed the C keys into Ω(C) as single-vertex cobar trees to compare
            # with the Hadamard product result from Delta.
            tensor_result = e_comodule_on_generator(elem)

            # Delta result (in HadamardProduct format)
            had_result = Delta(cobar_elem)

            # Compare: embed cooperad keys as cobar trees and convert to Hadamard keys
            tensor_dict = {}
            for tensor_basis, coeff in tensor_result:
                be_key, coop_key = tensor_basis
                # Embed cooperad key as single-vertex cobar tree
                cobar_key_raw = RootedTree(coop_key, *range(1, 3))
                # Normalize the cobar tree key
                cobar_normalized = OBH2(cobar_key_raw)
                for ck, cc in cobar_normalized:
                    had_key = (be_key, ck)
                    tensor_dict[had_key] = tensor_dict.get(had_key, QQ.zero()) + coeff * cc
            tensor_dict = {k: v for k, v in tensor_dict.items() if v != 0}

            had_dict = _as_dict(had_result)
            assert tensor_dict == had_dict, (
                f"Generator mismatch: tensor={tensor_dict}, had={had_dict}"
            )

    def test_nu_on_planar_decompose_cache_distinguishes_components(self):
        """The shared d_sigma cache must not collide across cooperad components."""
        from uconf.morphisms.e_comodule_morphism import _decompose_cache, _nu_on_planar

        class _FakeElement:
            def __init__(self, terms):
                self._terms = tuple(terms)

            def __iter__(self):
                return iter(self._terms)

            def __bool__(self):
                return bool(self._terms)

        class _FakeCooperadComponent:
            def __init__(self, label):
                self.label = label
                # Distinct cooperads whose components share basis keys.
                self.factory = object()

            def arity(self):
                return 2

            def base_ring(self):
                return QQ

            def _permute_on_basis(self, basis_key, sigma_tuple):
                return ((basis_key, QQ.one()),)

            def _from_dict(self, data, remove_zeros=True):
                return _FakeElement(tuple(data.items()))

            def d_sigma_decompose(self, element):
                head_key = next(iter(element))[0]
                if head_key != "root":
                    return {}
                transposition = SymmetricGroup(2)([2, 1])
                return {
                    transposition: _FakeElement(((f"{self.label}-next", QQ.one()),)),
                }

        class _FakeBarrattEcclesComponent:
            def rho(self, sigma_bar):
                be_key = tuple(tuple(sigma.tuple()) for sigma in sigma_bar)
                return ((be_key, QQ.one()),)

        class _FakeTarget:
            def _from_dict(self, data, remove_zeros=True):
                return dict(data)

        source = _FakeElement((("root", QQ.one()),))
        be_component = _FakeBarrattEcclesComponent()
        S2 = SymmetricGroup(2)
        identity = S2.identity()
        _decompose_cache.clear()
        try:
            first = _nu_on_planar(
                source,
                _FakeCooperadComponent("left"),
                be_component,
                S2,
                identity,
                _FakeTarget(),
            )
            second = _nu_on_planar(
                source,
                _FakeCooperadComponent("right"),
                be_component,
                S2,
                identity,
                _FakeTarget(),
            )
        finally:
            _decompose_cache.clear()

        assert any(coop_key == "left-next" for (_, coop_key) in first)
        assert any(coop_key == "right-next" for (_, coop_key) in second)
