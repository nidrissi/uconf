"""Static regressions; checked by test_typing.py, never executed."""

# An unused ignore is a failure: invalid calls must actually be rejected.
# pyright: reportUnnecessaryTypeIgnoreComment=error

from typing import assert_type

from sage.all import QQ, cached_function, cached_method

from uconf import (
    Associative,
    BarConstruction,
    BarrattEccles,
    CoAssociative,
    CobarConstruction,
    CoCommutative,
    Commutative,
    HadamardProduct,
    Lie,
    ShiftedCooperad,
    ShiftedOperad,
    Surjection,
    SurjectionDual,
)
from uconf.core.cooperad import Cooperad
from uconf.core.operad import Operad
from uconf.models.associative import AssociativeElement
from uconf.models.barratt_eccles import BarrattEcclesElement
from uconf.models.coassociative import CoAssociativeComponent, CoAssociativeElement
from uconf.models.cocommutative import CoCommutativeComponent, CoCommutativeElement
from uconf.models.commutative import CommutativeElement
from uconf.models.lie import LieComponent, LieElement
from uconf.models.surjection import SurjectionElement
from uconf.models.surjection_dual import SurjectionDualComponent, SurjectionDualElement


def needs_operad(operad: Operad) -> None: ...
def needs_cooperad(cooperad: Cooperad) -> None: ...


needs_operad(Lie)
needs_cooperad(CoAssociative)
needs_operad(CoAssociative)  # pyright: ignore[reportArgumentType]
needs_cooperad(Lie)  # pyright: ignore[reportArgumentType]
ShiftedOperad(CoAssociative, 1)  # pyright: ignore[reportArgumentType]
ShiftedCooperad(Lie, 1)  # pyright: ignore[reportArgumentType]
product = HadamardProduct(left_operad=Lie, right_operad=Surjection)
needs_operad(product.left_operad)
needs_operad(product.right_operad)
bar = BarConstruction(operad=product)
needs_operad(bar.operad)
needs_cooperad(CobarConstruction(cooperad=bar).cooperad)
BarConstruction(operad=CoAssociative)  # pyright: ignore[reportArgumentType]
CobarConstruction(cooperad=Lie)  # pyright: ignore[reportArgumentType]

component = Lie(2, QQ)
assert_type(Lie.Element, type[LieElement])
assert_type(BarrattEccles.Element, type[BarrattEcclesElement])
assert_type(Surjection.Element, type[SurjectionElement])
assert_type(SurjectionDual.Element, type[SurjectionDualElement])
assert_type(component, LieComponent)
element = component.term((1,))
assert_type(element, LieElement)
assert_type(element.parent(), LieComponent)
assert_type(element.boundary(), LieElement)
assert_type(component.sum([element]), LieElement)
assert_type(component.element_class, type[LieElement])
assert_type(len(element), int)
assert_type(element.length(), int)
element.support().append((1,))  # pyright: ignore[reportAttributeAccessIssue]
element.missing_attribute()  # pyright: ignore[reportAttributeAccessIssue]
assert_type(component._basis_keys(), list[tuple[int, ...]])
component._basis_keys(1)  # pyright: ignore[reportCallIssue]
component._assoc_from_basis_key("wrong")  # pyright: ignore[reportArgumentType]


# Dual components inherit the primal implementation but build cooperad elements.
assoc = Associative(2, QQ).term((1, 2))
assert_type(assoc, AssociativeElement)
assert_type(Associative(2, QQ).factory.unit(QQ), AssociativeElement)
assert_type(assoc.parent().factory.compose(assoc, 1, assoc), AssociativeElement)
needs_cooperad(assoc.parent().factory)  # pyright: ignore[reportArgumentType]
assoc.counit()  # pyright: ignore[reportAttributeAccessIssue]
coassoc = CoAssociative(2, QQ)((1, 2))
assert_type(coassoc, CoAssociativeElement)
assert_type(coassoc.parent(), CoAssociativeComponent)
assert_type(coassoc.permute([2, 1]).reduced(), CoAssociativeElement)
coassoc.parent().factory.counit(coassoc)
needs_operad(coassoc.parent().factory)  # pyright: ignore[reportArgumentType]
coassoc.missing_attribute()  # pyright: ignore[reportAttributeAccessIssue]
CoAssociative.counit(assoc)  # pyright: ignore[reportArgumentType]

comm = Commutative(2, QQ)(())
assert_type(Commutative(2, QQ).factory.unit(QQ), CommutativeElement)
assert_type(comm.parent().factory.compose(comm, 1, comm), CommutativeElement)
cocom = next(CoCommutative(2, QQ).basis_iter(0))
assert_type(cocom, CoCommutativeElement)
assert_type(cocom.parent(), CoCommutativeComponent)
assert_type(cocom.parent().zero(), CoCommutativeElement)
needs_cooperad(cocom.parent().factory)
cocom.infinitesimal_cocompose(1, 1, 2)

surj = Surjection(2, QQ)((1, 2))
assert_type(surj, SurjectionElement)
assert_type(Surjection(2, QQ).factory.unit(QQ), SurjectionElement)
assert_type(surj.parent().factory.compose(surj, 1, surj), SurjectionElement)
dual = SurjectionDual(2, QQ).term((1, 2, 1))
assert_type(dual, SurjectionDualElement)
assert_type(dual.parent(), SurjectionDualComponent)
assert_type(dual.parent().monomial((1, 2)), SurjectionDualElement)
assert_type(dual.parent().boundary(dual), SurjectionDualElement)
needs_cooperad(dual.parent().factory)
assert_type(dual.reduced().complexity(), int)
dual.missing_attribute()  # pyright: ignore[reportAttributeAccessIssue]


class CachedExample:
    @cached_method
    def render(self, count: int, *, prefix: str = "") -> str:
        return prefix + str(count)

    @cached_method
    def no_args(self) -> int:
        return 1

    @cached_method(key=lambda self, count: count, do_pickle=True)
    def configured(self, count: int = 0) -> str:
        return str(count)

    @cached_method()
    def join(self, *parts: str) -> str:
        return "".join(parts)

    @cached_method
    def total(self, **counts: int) -> int:
        return sum(counts.values())


example = CachedExample()
assert_type(example.render(1, prefix="x"), str)
assert_type(CachedExample.render(example, 1), str)
assert_type(CachedExample.render.cached(example, 1), str)
assert_type(example.render.f(example, 1), str)
assert_type(example.no_args(), int)
assert_type(example.no_args.cache, int | None)
assert_type(example.no_args.f(example), int)
assert_type(example.configured(), str)
assert_type(example.configured(count=2), str)
assert_type(example.join("x", "y"), str)
assert_type(CachedExample.join(example, "x"), str)
assert_type(example.total(x=1, y=2), int)
assert_type(CachedExample.total(example, x=1), int)
assert_type(example.render.is_in_cache(1), bool)
assert_type(example.render.cached(1), str)
example.render.set_cache("cached", 1)
example.render.clear_cache()
example.no_args.set_cache(2)
assert_type(example.no_args.is_in_cache(), bool)
example.render("wrong")  # pyright: ignore[reportArgumentType]
example.render(1, prefix=2)  # pyright: ignore[reportArgumentType]
example.render()  # pyright: ignore[reportCallIssue]
example.no_args(1)  # pyright: ignore[reportCallIssue]
CachedExample.no_args(example)  # pyright: ignore[reportCallIssue]
example.render.f(1)  # pyright: ignore[reportCallIssue]
example.join("x", 1)  # pyright: ignore[reportArgumentType]
example.total(x="wrong")  # pyright: ignore[reportArgumentType]
example.configured("wrong")  # pyright: ignore[reportArgumentType]
example.render.is_in_cache("wrong")  # pyright: ignore[reportArgumentType]
example.render.set_cache(1, 1)  # pyright: ignore[reportArgumentType]
example.no_args.set_cache("wrong")  # pyright: ignore[reportArgumentType]
CachedExample.render(example, "wrong")  # pyright: ignore[reportArgumentType]
CachedExample.render(object(), 1)  # pyright: ignore[reportArgumentType]
CachedExample.render.cached(example, "wrong")  # pyright: ignore[reportArgumentType]


@cached_function
def cached_length(value: str) -> int:
    return len(value)


assert_type(cached_length("value"), int)
cached_length(1)  # pyright: ignore[reportArgumentType]
