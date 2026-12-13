"""Signature-preserving types for Sage's cache decorators and callers."""

from collections.abc import Callable, Iterable
from typing import Any, Concatenate, ParamSpec, Protocol, TypeVar, overload

_T = TypeVar("_T")
_P = ParamSpec("_P")
_R = TypeVar("_R")

def dict_key(o: Any) -> Any: ...
def cache_key(o: Any) -> Any: ...

class _CachedCallable[**P, R]:
    __name__: str
    def __call__(self, *args: P.args, **kwds: P.kwargs) -> R: ...
    def cached(self, *args: P.args, **kwds: P.kwargs) -> R: ...
    def is_in_cache(self, *args: P.args, **kwds: P.kwargs) -> bool: ...
    def set_cache(self, value: R, /, *args: P.args, **kwds: P.kwargs) -> None: ...
    def get_key(self, *args: P.args, **kwds: P.kwargs) -> Any: ...
    def clear_cache(self) -> None: ...
    def precompute(self, arglist: Iterable[Any], num_processes: int = 1) -> None: ...
    cache: dict[Any, R]

class CachedFunction[**P, R](_CachedCallable[P, R]):
    def __init__(
        self,
        f: Callable[P, R],
        *,
        classmethod: bool = False,
        name: str | None = None,
        key: Callable[..., Any] | None = None,
        do_pickle: bool = False,
    ) -> None: ...
    f: Callable[P, R]

class CachedMethodCaller[T, **P, R](_CachedCallable[P, R]):
    # Sage stores the original, unbound function even on a bound caller.
    f: Callable[Concatenate[T, P], R]

class CachedMethodCallerNoArgs[T, R]:
    # Sage stores one result directly and uses None for an empty cache.
    __name__: str
    cache: R | None
    f: Callable[[T], R]
    def __call__(self) -> R: ...
    def is_in_cache(self) -> bool: ...
    def set_cache(self, value: R) -> None: ...
    def clear_cache(self) -> None: ...

class _AcceptsKwargs(Protocol):
    def __call__(self, inst: Any, /, **kwargs: Any) -> Any: ...

class CachedMethod[T, **P, R]:
    def __init__(
        self,
        f: Callable[Concatenate[T, P], R],
        name: str | None = None,
        key: Callable[..., Any] | None = None,
        do_pickle: bool = False,
    ) -> None: ...
    def __call__(self, inst: T, /, *args: P.args, **kwds: P.kwargs) -> R: ...
    # Pyright also matches *args and **kwargs against []. Check those first
    # so only genuinely parameterless methods get Sage's single-value cache.
    @overload
    def __get__(
        self: CachedMethod[T, Concatenate[Any, ...], R] | _AcceptsKwargs,
        inst: None,
        cls: type[T],
    ) -> CachedFunction[Concatenate[T, P], R]: ...
    @overload
    def __get__(
        self: CachedMethod[T, Concatenate[Any, ...], R] | _AcceptsKwargs,
        inst: T,
        cls: type[T] | None = None,
    ) -> CachedMethodCaller[T, P, R]: ...
    @overload
    def __get__(
        self: CachedMethod[T, [], R], inst: T | None, cls: type[T] | None = None
    ) -> CachedMethodCallerNoArgs[T, R]: ...
    @overload
    def __get__(self, inst: None, cls: type[T]) -> CachedFunction[Concatenate[T, P], R]: ...
    @overload
    def __get__(self, inst: T, cls: type[T] | None = None) -> CachedMethodCaller[T, P, R]: ...

@overload
def cached_method[T, **P, R](
    f: Callable[Concatenate[T, P], R],
    *,
    name: str | None = None,
    key: Callable[..., Any] | None = None,
    do_pickle: bool = False,
) -> CachedMethod[T, P, R]: ...
@overload
def cached_method(
    f: None = None,
    *,
    name: str | None = None,
    key: Callable[..., Any] | None = None,
    do_pickle: bool = False,
) -> Callable[[Callable[Concatenate[_T, _P], _R]], CachedMethod[_T, _P, _R]]: ...
@overload
def cached_function[**P, R](
    f: Callable[P, R],
    *,
    name: str | None = None,
    key: Callable[..., Any] | None = None,
    do_pickle: bool = False,
) -> CachedFunction[P, R]: ...
@overload
def cached_function(
    f: None = None,
    *,
    name: str | None = None,
    key: Callable[..., Any] | None = None,
    do_pickle: bool = False,
) -> Callable[[Callable[_P, _R]], CachedFunction[_P, _R]]: ...

# The remainder of Sage's cache module is outside this local stub's scope.
def __getattr__(name: str) -> Any: ...
