"""Regression tests for the operad/cooperad base classes and protocols."""

import pickle

import pytest
from sage.all import GF, QQ, ZZ

from uconf import (
    Associative,
    BarConstruction,
    BarrattEccles,
    CoAssociative,
    CobarConstruction,
    CoCommutative,
    Commutative,
    ComponentBase,
    Cooperad,
    ElementBase,
    HadamardProduct,
    Lie,
    Operad,
    ShiftedCooperad,
    ShiftedOperad,
    Surjection,
    SurjectionDual,
)
from uconf.core.cooperad import CooperadElement
from uconf.core.quasi_planar import QuasiPlanarProtocol

OPERADS = [
    Surjection,
    BarrattEccles,
    Associative,
    Commutative,
    Lie,
    ShiftedOperad(Lie, 1),
    HadamardProduct(Surjection, Associative),
    HadamardProduct(Lie, Commutative),
    HadamardProduct(BarrattEccles, Surjection),
    CobarConstruction(SurjectionDual),
    CobarConstruction(CoAssociative),
    CobarConstruction(CoCommutative),
]

COOPERADS = [
    SurjectionDual,
    CoAssociative,
    CoCommutative,
    ShiftedCooperad(SurjectionDual, 1),
    BarConstruction(Surjection),
    BarConstruction(Associative),
    BarConstruction(Commutative),
    BarConstruction(Lie),
    BarConstruction(BarrattEccles),
]


@pytest.mark.parametrize("r", range(1, 5))
@pytest.mark.parametrize("operad", OPERADS)
def test_operad_component(operad: Operad, r: int) -> None:
    """Operads are ``Operad`` instances whose components point back to them."""
    assert isinstance(operad, Operad)
    assert not isinstance(operad, Cooperad)
    component = operad(r, QQ)
    assert isinstance(component, ComponentBase)
    assert component.factory is operad
    assert component.arity() == r
    assert component.connectivity == operad.connectivity
    assert isinstance(operad.unit(QQ), ElementBase)


@pytest.mark.parametrize("r", range(1, 5))
@pytest.mark.parametrize("cooperad", COOPERADS)
def test_cooperad_component(cooperad: Cooperad, r: int) -> None:
    """Cooperads are ``Cooperad`` instances whose elements carry the structure maps."""
    assert isinstance(cooperad, Cooperad)
    assert not isinstance(cooperad, Operad)
    component = cooperad(r, QQ)
    assert isinstance(component, ComponentBase)
    assert component.factory is cooperad
    assert issubclass(component.element_class, CooperadElement)


@pytest.mark.parametrize("sequence", OPERADS + COOPERADS)
def test_sequence_is_unique_and_picklable(sequence) -> None:
    """Operads and their components survive pickling as the same objects."""
    assert pickle.loads(pickle.dumps(sequence)) is sequence
    component = sequence(2, QQ)
    assert pickle.loads(pickle.dumps(component)) is component


@pytest.mark.parametrize(
    "positional, by_keyword",
    [
        (ShiftedOperad(Lie, 1), ShiftedOperad(shift_degree=1, operad=Lie)),
        (
            ShiftedCooperad(CoAssociative, 1),
            ShiftedCooperad(cooperad=CoAssociative, shift_degree=1),
        ),
        (
            HadamardProduct(Lie, Surjection),
            HadamardProduct(left_operad=Lie, right_operad=Surjection),
        ),
        (BarConstruction(Lie), BarConstruction(operad=Lie)),
        (CobarConstruction(CoAssociative), CobarConstruction(cooperad=CoAssociative)),
    ],
)
def test_sequence_constructor_keywords_preserve_identity(positional, by_keyword):
    """Structure maps check the owning sequence by identity."""
    assert by_keyword is positional
    assert by_keyword(2, QQ) is positional(2, QQ)


@pytest.mark.parametrize("r", range(1, 5))
@pytest.mark.parametrize(
    "operad",
    [Surjection, BarrattEccles, Associative],
)
def test_planar_operad_protocol(operad: Operad, r: int) -> None:
    """Check that arity components satisfy the quasi-planar protocol."""
    assert isinstance(operad(r, QQ), QuasiPlanarProtocol), (
        f"{operad.__name__} should satisfy QuasiPlanarProtocol."
    )


def test_dual_components_reuse_primal_modules() -> None:
    """The dual models are cooperads built on the primal graded modules."""
    assert isinstance(CoAssociative(3, QQ), Associative.Component)
    assert isinstance(CoCommutative(3, QQ), Commutative.Component)
    assert isinstance(SurjectionDual(3, QQ), Surjection.Component)
    assert CoAssociative(3, QQ) is not Associative(3, QQ)
    assert CoAssociative(3, QQ).factory is CoAssociative
    assert CoCommutative(3, QQ) is not Commutative(3, QQ)
    assert CoCommutative(3, QQ).factory is CoCommutative


@pytest.mark.parametrize(
    "shift, sequence", [(ShiftedOperad, Associative), (ShiftedCooperad, CoAssociative)]
)
@pytest.mark.parametrize("source_ring, target_ring", [(QQ, QQ), (ZZ, QQ), (ZZ, GF(2))])
def test_nested_shift_accepts_its_immediate_base(shift, sequence, source_ring, target_ring) -> None:
    inner = shift(sequence, 1)
    outer = shift(inner, 2)
    target = outer(2, target_ring)
    x = inner(2, source_ring)({(1, 2): source_ring(3), (2, 1): source_ring(2)})
    expected = inner(2, target_ring)({(1, 2): target_ring(3), (2, 1): target_ring(2)})
    for source in (x, outer(2, source_ring)(x)):
        converted = target(source)
        assert converted.parent() is target
        assert converted.base_element() == expected
        assert all(c.parent() is target_ring for _, c in converted)
    with pytest.raises(TypeError):
        target(inner(3, source_ring)((1, 2, 3)))
    with pytest.raises(TypeError):
        target(shift(sequence, 2)(2, source_ring)((1, 2)))


def test_wrapper_constructors_and_cooperad_maps_check_ownership() -> None:
    """Wrappers reject elements from different wrapper instances or arities."""
    from uconf.core.trees import RootedTree

    h1 = HadamardProduct(Lie, Surjection)
    h2 = HadamardProduct(Surjection, Lie)
    hx = h1(2, QQ)(((1,), (1, 2)))
    with pytest.raises(TypeError):
        h2(2, QQ)(hx)
    with pytest.raises(TypeError):
        h1(3, QQ)(hx)

    s1 = ShiftedOperad(Lie, 1)
    s2 = ShiftedOperad(Surjection, 1)
    sx = s2(2, QQ)((1, 2))
    with pytest.raises(TypeError):
        s1(2, QQ)(sx)
    with pytest.raises(TypeError):
        s2(3, QQ)(sx)

    sc1 = ShiftedCooperad(CoAssociative, 1)
    sc2 = ShiftedCooperad(CoAssociative, 2)
    scx = sc2(2, QQ)((1, 2))
    with pytest.raises(TypeError):
        sc1(2, QQ)(scx)
    with pytest.raises(TypeError):
        sc2(3, QQ)(scx)
    with pytest.raises(TypeError):
        sc1.counit(scx)
    with pytest.raises(TypeError):
        sc1.reduced(scx)
    with pytest.raises(TypeError):
        sc1.infinitesimal_cocompose(scx, 1, 1, 2)

    # Shifted wrappers forward non-tuple basis keys (e.g. RootedTree) to base parent.
    shifted_bar = ShiftedCooperad(BarConstruction(Lie), 1)
    tree = RootedTree((1,), 1, 2)
    elem = shifted_bar(2, QQ)(tree)
    assert elem.parent() is shifted_bar(2, QQ)
    assert list(elem.support()) == [tree]


# ---------------------------------------------------------------------------
# unit_key tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("operad", "expected_key"),
    [
        (Associative, (1,)),
        (Commutative, ()),
        (Lie, ()),
        (Surjection, (1,)),
    ],
)
def test_operad_unit_key(operad: Operad, expected_key) -> None:
    """unit_key() on operad instances returns the correct constant."""
    assert operad.unit_key() == expected_key, (
        f"{operad.__name__}.unit_key() should return {expected_key!r}."
    )


@pytest.mark.parametrize(
    ("operad", "expected_key"),
    [
        (Associative, (1,)),
        (Commutative, ()),
        (Lie, ()),
        (Surjection, (1,)),
    ],
)
def test_component_unit_key(operad: Operad, expected_key) -> None:
    """unit_key() on arity-1 component instances returns the same key."""
    component = operad(1, QQ)
    assert component.unit_key() == expected_key, (
        f"{operad.__name__}(1, QQ).unit_key() should return {expected_key!r}."
    )


@pytest.mark.parametrize(
    "operad",
    [Associative, Commutative, Lie, Surjection, BarrattEccles],
)
def test_unit_key_consistent_with_unit(operad: Operad) -> None:
    """unit_key() should equal the sole basis key of unit()."""
    unit_elem = operad.unit(QQ)
    support = list(unit_elem.support())
    assert len(support) == 1, f"{operad.__name__}.unit() should have exactly one basis key."
    assert operad.unit_key() == support[0], (
        f"{operad.__name__}.unit_key() should match the basis key of unit()."
    )


@pytest.mark.parametrize(
    ("cooperad", "expected_key"),
    [
        (CoAssociative, (1,)),
        (CoCommutative, ()),
        (SurjectionDual, (1,)),
    ],
)
def test_cooperad_unit_key(cooperad: Cooperad, expected_key) -> None:
    """unit_key() on cooperad instances returns the counit generator key."""
    assert cooperad.unit_key() == expected_key, (
        f"{cooperad.__name__}.unit_key() should return {expected_key!r}."
    )


@pytest.mark.parametrize(
    "operad",
    [Surjection, Associative, Commutative, Lie, BarrattEccles],
)
def test_bar_construction_unit_key(operad: Operad) -> None:
    """BarConstruction unit_key is 1 (the single-leaf tree key)."""
    bar = BarConstruction(operad)
    assert bar.unit_key() == 1, f"BarConstruction({operad.__name__}).unit_key() should return 1."
    assert bar(1, QQ).unit_key() == 1


@pytest.mark.parametrize(
    "cooperad",
    [SurjectionDual, CoAssociative, CoCommutative],
)
def test_cobar_construction_unit_key(cooperad: Cooperad) -> None:
    """CobarConstruction unit_key is 1 (the single-leaf tree key)."""
    cobar = CobarConstruction(cooperad)
    assert cobar.unit_key() == 1, (
        f"CobarConstruction({cooperad.__name__}).unit_key() should return 1."
    )
    assert cobar(1, QQ).unit_key() == 1


@pytest.mark.parametrize(
    ("left_operad", "right_operad"),
    [
        (Surjection, Associative),
        (Lie, Commutative),
    ],
)
def test_hadamard_unit_key(left_operad: Operad, right_operad: Operad) -> None:
    """HadamardProduct unit_key is the pair of the factors' unit keys."""
    had = HadamardProduct(left_operad, right_operad)
    expected = (left_operad.unit_key(), right_operad.unit_key())
    assert had.unit_key() == expected, (
        f"HadamardProduct({left_operad.__name__}, {right_operad.__name__}).unit_key() "
        f"should return {expected!r}."
    )
    assert had(1, QQ).unit_key() == expected


@pytest.mark.parametrize(
    ("operad", "shift", "expected_key"),
    [
        (Surjection, 1, (1,)),
        (Lie, 2, ()),
        (Associative, 1, (1,)),
    ],
)
def test_shifted_operad_unit_key(operad: Operad, shift: int, expected_key) -> None:
    """ShiftedOperad unit_key delegates to the underlying operad."""
    shifted = ShiftedOperad(operad, shift)
    assert shifted.unit_key() == expected_key, (
        f"ShiftedOperad({operad.__name__}, {shift}).unit_key() should return {expected_key!r}."
    )
    assert shifted(1, QQ).unit_key() == expected_key


@pytest.mark.parametrize(
    ("cooperad", "shift", "expected_key"),
    [
        (SurjectionDual, 1, (1,)),
        (CoCommutative, 2, ()),
        (CoAssociative, 1, (1,)),
    ],
)
def test_shifted_cooperad_unit_key(cooperad: Cooperad, shift: int, expected_key) -> None:
    """ShiftedCooperad unit_key delegates to the underlying cooperad."""
    shifted = ShiftedCooperad(cooperad, shift)
    assert shifted.unit_key() == expected_key, (
        f"ShiftedCooperad({cooperad.__name__}, {shift}).unit_key() should return {expected_key!r}."
    )
    assert shifted(1, QQ).unit_key() == expected_key
