"""Fixtures and helpers for the tests of the ebaml package."""

import ast
import asyncio
import builtins
import copy
import functools
import hashlib
import inspect
import os
import types
import typing
from collections.abc import Callable, Coroutine, Mapping, MutableMapping, MutableSequence, Sequence
from pathlib import Path
from typing import Any, override

import attrs
import interpret
import joblib  # ruff: ignore[banned-api] -- the test writes the joblib file that ebaml-mcp loads
import narwhals as nw
import numpy as np
import numpy.typing as npt
import pandas as pd  # ruff: ignore[banned-api] -- the test builds the pandas frame that interpret fits on
import pytest
from beartype.door import is_bearable

import baml_sdk
from ebaml.core.custom_types import FeatureValue, Frame
from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from ebaml.graphs.model_kinds import ModelKind

type PandasFrame = pd.DataFrame
type FittedClassifier = tuple[ExplainableBoostingClassifier, PandasFrame]
type FittedRegressor = tuple[ExplainableBoostingRegressor, PandasFrame]

# The missing value of a nullable pandas column.
MISSING_VALUE: FeatureValue = pd.NA


def frame_of_columns(columns: Mapping[str, npt.ArrayLike | pd.api.extensions.ExtensionArray]) -> PandasFrame:
    """Build the pandas frame that interpret fits on from the values of each column.

    Returns
    -------
    PandasFrame
        The frame. Its column names are the keys.

    """
    return pd.DataFrame(columns)


def frame_of_rows(rows: Sequence[Mapping[str, FeatureValue]]) -> PandasFrame:
    """Build a pandas frame from the instances, one row for each.

    Returns
    -------
    PandasFrame
        The frame. Its column names are the keys of the instances.

    """
    return pd.DataFrame(list(rows))


def frame_of_matrix(matrix: npt.NDArray[np.floating], columns: Sequence[str]) -> PandasFrame:
    """Build a pandas frame from a matrix, and name its columns.

    Returns
    -------
    PandasFrame
        The frame.

    """
    return pd.DataFrame(matrix, columns=list(columns))


def categorical(values: np.ndarray) -> pd.api.extensions.ExtensionArray:
    """Make the categorical column of a pandas frame.

    Returns
    -------
    pd.api.extensions.ExtensionArray
        The categorical column. Its categories are the distinct values.

    """
    return pd.Categorical(values)


def save_model(model: object, path: Path) -> None:
    """Write ``model`` to a joblib file, as the user of ``ebaml-mcp`` does.

    The test of the loader writes the file, so only this function imports ``joblib``.
    """
    joblib.dump(model, path)


# `baml generate` writes the signatures of the SDK functions only to this stub. At run time each function takes
# (*args, **kwargs), so inspect.signature cannot see the parameters.
SDK_STUB: Path = Path(baml_sdk.__file__).with_suffix(".pyi")


@attrs.frozen(kw_only=True)
class FitOptions:
    """The settings of a model that ``fit_ebm`` fits, other than ``interactions`` and ``random_state``.

    ``regression`` picks a regressor instead of a classifier. ``outer_bags``, ``feature_types``, ``max_bins`` and
    ``max_interaction_bins`` keep the defaults of ``interpret``.
    """

    regression: bool = False
    outer_bags: int = 14
    feature_types: Sequence[str | Sequence[str]] | None = None
    max_bins: int = 1024
    max_interaction_bins: int = 64


@pytest.fixture(scope="session")
def fit_ebm() -> Callable[..., ExplainableBoostingClassifier | ExplainableBoostingRegressor]:
    """Return a function that fits an EBM, or reads the same fit from the cache directory.

    ``scripts/mutation/run.py`` sets ``EBAML_FIT_CACHE`` to a directory. Every mutant runs the tests in a new
    process, and a fit takes seconds, so the processes share the fitted models through that
    directory. Without the variable, the function fits the model every time. A mutant changes ``ebaml`` only, so a
    fit does not depend on the mutant.

    Returns
    -------
    Callable[..., ExplainableBoostingClassifier | ExplainableBoostingRegressor]
        The function. It takes the data, the target, the ``interactions`` and ``random_state`` of the model, and the
        other settings of the model as ``FitOptions``.

    """
    cache = os.environ.get("EBAML_FIT_CACHE")

    def fit(
        data: pd.DataFrame,
        target: object,
        *,
        interactions: int,
        random_state: int,
        options: FitOptions = FitOptions(),
    ) -> ExplainableBoostingClassifier | ExplainableBoostingRegressor:
        params = {"interactions": interactions, "random_state": random_state, **attrs.asdict(options)}
        model_class = ExplainableBoostingRegressor if options.regression else ExplainableBoostingClassifier
        ebm = model_class(
            interactions=interactions,
            random_state=random_state,
            outer_bags=options.outer_bags,
            feature_types=options.feature_types,
            max_bins=options.max_bins,
            max_interaction_bins=options.max_interaction_bins,
        )
        if not cache:
            return ebm.fit(data, target)
        digest = hashlib.sha256(interpret.__version__.encode())
        for part in (repr(sorted(params.items())), repr(list(data.columns)), repr(list(data.dtypes))):
            digest.update(part.encode())
        digest.update(pd.util.hash_pandas_object(data).to_numpy().tobytes())
        digest.update(np.asarray(target).tobytes())
        path = Path(cache) / f"{digest.hexdigest()}.joblib"
        if path.exists():
            cached = joblib.load(path)
            assert isinstance(cached, model_class)
            return cached
        ebm.fit(data, target)
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        joblib.dump(ebm, partial)
        partial.replace(path)  # one step, so another process never reads a half-written file
        return ebm

    return fit


@pytest.fixture(scope="module")
def continuous_ebm(
    fit_ebm: Callable[..., ExplainableBoostingClassifier],
) -> tuple[ExplainableBoostingClassifier, pd.DataFrame]:
    rng = np.random.default_rng(2)
    data = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600), "c": rng.choice(["x", "y"], 600)})
    noise = rng.normal(size=600)
    target = ((2 * data["a"] + 0.3 * data["b"] + (data["c"] == "x") + noise) > 0).astype(int)
    return fit_ebm(data, target, interactions=0, random_state=0), data


@pytest.fixture(scope="module")
def regression_ebm(
    fit_ebm: Callable[..., ExplainableBoostingClassifier | ExplainableBoostingRegressor],
) -> ExplainableBoostingRegressor:
    rng = np.random.default_rng(3)
    data = pd.DataFrame({"a": rng.normal(size=400), "c": rng.choice(["x", "y"], 400)})
    target = 2 * data["a"] + (data["c"] == "x") + rng.normal(size=400)
    ebm = fit_ebm(data, target, interactions=0, random_state=0, options=FitOptions(regression=True))
    assert isinstance(ebm, ExplainableBoostingRegressor)
    return ebm


@pytest.fixture(scope="module")
def multiclass_ebm(
    fit_ebm: Callable[..., ExplainableBoostingClassifier | ExplainableBoostingRegressor],
) -> ExplainableBoostingClassifier:
    rng = np.random.default_rng(4)
    data = pd.DataFrame({"a": rng.normal(size=600), "c": rng.choice(["x", "y"], 600)})
    signal = data["a"] + 0.5 * (data["c"] == "x") + rng.normal(scale=0.3, size=600)
    target = np.where(signal > 0.7, "high", np.where(signal < -0.3, "low", "mid"))
    ebm = fit_ebm(data, target, interactions=0, random_state=0)
    assert isinstance(ebm, ExplainableBoostingClassifier)
    return ebm


# The models that an explanation covers only in part: every kind, with an interaction term or without a main effect.
PARTIAL_KINDS: tuple[str, ...] = ("binary", "multiclass", "regressor")
PARTIAL_CASES: tuple[str, ...] = ("interaction", "removed_term")
REMOVED_FEATURE = "a"


@pytest.fixture(scope="session")
def partial_models(
    fit_ebm: Callable[..., ExplainableBoostingClassifier | ExplainableBoostingRegressor],
) -> dict[tuple[str, str], tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, PandasFrame]]:
    """Fit, for each model kind, a model with one interaction term and a model without the main effect of ``a``.

    Returns
    -------
    dict[tuple[str, str], tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, PandasFrame]]
        The model and its training data, by kind (``PARTIAL_KINDS``) and case (``PARTIAL_CASES``).

    """
    random_generator = np.random.default_rng(5)
    data = pd.DataFrame({
        "a": random_generator.normal(size=400),
        "b": random_generator.normal(size=400),
        "c": random_generator.choice(["x", "y"], 400),
    })
    signal = data["a"] * data["b"] + data["a"] + random_generator.normal(scale=0.2, size=400)
    targets = {
        "binary": (signal > 0).astype(int),
        "multiclass": np.where(signal > 0.7, "high", np.where(signal < -0.3, "low", "mid")),
        "regressor": signal,
    }
    models = {}
    for kind, target in targets.items():
        regression = kind == "regressor"
        with_interaction = fit_ebm(
            data,
            target,
            interactions=1,
            random_state=0,
            options=FitOptions(regression=regression),
        )
        assert sum(len(features) > 1 for features in with_interaction.term_features_) == 1
        models[kind, "interaction"] = (with_interaction, data)
        without_term = copy.deepcopy(
            fit_ebm(data, target, interactions=0, random_state=0, options=FitOptions(regression=regression)),
        )
        models[kind, "removed_term"] = (without_term.remove_terms([REMOVED_FEATURE]), data)
    return models


THREE_FEATURE_TERM = "a & b & c"


@pytest.fixture
def three_feature_model(
    partial_models: dict[
        tuple[str, str],
        tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, PandasFrame],
    ],
) -> tuple[ExplainableBoostingClassifier, PandasFrame]:
    """Add a term of three features to the binary model with one pair term.

    interpret hangs here when it fits a term of three features, so the fixture appends the term to a fitted model.
    Each entry point must reject the model before it reads the scores of the term.

    Returns
    -------
    tuple[ExplainableBoostingClassifier, PandasFrame]
        The model and its training data.

    """
    ebm, data = partial_models["binary", "interaction"]
    assert isinstance(ebm, ExplainableBoostingClassifier)
    model = copy.deepcopy(ebm)
    model.term_features_ = [*model.term_features_, (0, 1, 2)]
    model.term_names_ = [*model.term_names_, THREE_FEATURE_TERM]
    model.term_scores_ = [*model.term_scores_, np.ones((4, 4, 4))]
    return model, data


@pytest.fixture
def zero_pair_models(
    partial_models: dict[
        tuple[str, str],
        tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, PandasFrame],
    ],
) -> dict[str, tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, PandasFrame]]:
    """Set the scores of the pair term of each model with one pair term to zero.

    Returns
    -------
    dict[str, tuple[ExplainableBoostingClassifier | ExplainableBoostingRegressor, PandasFrame]]
        The model and its training data, by kind (``PARTIAL_KINDS``).

    """
    models = {}
    for kind in PARTIAL_KINDS:
        ebm, data = partial_models[kind, "interaction"]
        model = copy.deepcopy(ebm)
        pair = next(index for index, features in enumerate(model.term_features_) if len(features) > 1)
        model.term_scores_[pair] = np.zeros_like(model.term_scores_[pair])
        models[kind] = (model, data)
    return models


# fake_model builds EBM instances with preset attributes, so tests can pass them where an EBM type is required.
def fake_model(**attributes: object) -> ExplainableBoostingClassifier:
    """Build an EBM without fitting it, and set the given attributes on it.

    Returns
    -------
    ExplainableBoostingClassifier
        An instance that passes the runtime type check but has only the given attributes.

    """
    model = ExplainableBoostingClassifier.__new__(ExplainableBoostingClassifier)
    vars(model).update(attributes)
    return model


def instance_of(data: pd.DataFrame, index: int) -> dict[str, FeatureValue]:
    """Read one row of ``data`` as the instance of a local explanation, with the column names as keys.

    Returns
    -------
    dict[str, FeatureValue]
        The value of every feature, by feature name.

    """
    return {str(name): value for name, value in data.iloc[index].items()}


def returning[T](value: T) -> Callable[..., T]:
    """Build a fake function that takes any arguments and returns ``value``.

    Returns
    -------
    Callable[..., T]
        The fake.

    """

    def fake(*_args: object, **_kwargs: object) -> T:
        return value

    return fake


def awaiting[T](fake: Callable[..., T]) -> Callable[..., Coroutine[None, None, T]]:
    """Turn a fake into a coroutine function, for code that awaits the function that the fake replaces.

    Returns
    -------
    Callable[..., Coroutine[None, None, T]]
        A coroutine function that gives the reply of ``fake``.

    """

    async def fake_async(*args: object, **kwargs: object) -> T:
        await asyncio.sleep(0)
        return fake(*args, **kwargs)

    return fake_async


def recording[T](calls: MutableMapping[str, Any], value: T) -> Callable[..., T]:
    """Build a fake function that stores its keyword arguments in ``calls`` and returns ``value``.

    Returns
    -------
    Callable[..., T]
        The fake.

    """

    def fake(**kwargs: object) -> T:
        calls.update(kwargs)
        return value

    return fake


def appending[T](calls: MutableSequence[dict[str, Any]], value: T) -> Callable[..., T]:
    """Build a fake function that appends its keyword arguments to ``calls`` and returns ``value``.

    Returns
    -------
    Callable[..., T]
        The fake.

    """

    def fake(**kwargs: object) -> T:
        calls.append(kwargs)
        return value

    return fake


@functools.cache
def _sdk_stub() -> ast.Module:
    return ast.parse(SDK_STUB.read_text(encoding="utf-8"))


@functools.cache
def _sdk_functions() -> dict[str, ast.FunctionDef]:
    return {node.name: node for node in _sdk_stub().body if isinstance(node, ast.FunctionDef)}


@functools.cache
def _sdk_async_nodes() -> dict[str, ast.AsyncFunctionDef]:
    return {node.name: node for node in _sdk_stub().body if isinstance(node, ast.AsyncFunctionDef)}


def _sdk_async_functions() -> frozenset[str]:
    return frozenset(_sdk_async_nodes())


def sdk_function_names() -> frozenset[str]:
    """List the functions that the generated stub declares, whether they are plain or ``async``.

    Returns
    -------
    frozenset[str]
        The names.

    """
    return frozenset(_sdk_functions()) | _sdk_async_functions()


class _UnknownNameError(LookupError):
    """The annotation names a type that exists only in the stub, such as ``UNSET``."""


def _lookup(name: str) -> object:
    if name == "UNSET":
        # The stub marks "argument left out" with UNSET in a union such as `ModelSpec | None | UNSET`. A fake never
        # gets the marker, so for the check it stands for None, and the rest of the union stays checkable.
        return type(None)
    for namespace in (baml_sdk, builtins):
        if hasattr(namespace, name):
            return getattr(namespace, name)
    raise _UnknownNameError(name)


def _subscript(origin: object, item: object) -> object:
    if not hasattr(origin, "__getitem__"):
        raise _UnknownNameError(repr(origin))
    # a special form of typing, such as typing.Union, has no static type that takes arguments in square brackets
    generic: Any = origin
    built: object = generic[item]
    return built


def _build(node: ast.expr) -> object:
    """Build the type that an annotation of the stub names, by name lookup only, so no code of the stub runs.

    Returns
    -------
    object
        The type.

    Raises
    ------
    _UnknownNameError
        If a name is neither in ``baml_sdk``, nor in ``typing``, nor a builtin.

    """
    match node:
        case ast.Constant(value=value):
            built = value
        case ast.Name(id=name):
            built = _lookup(name)
        case ast.Attribute(value=ast.Name(id="typing"), attr=name):
            # the stub spells a list as typing.List, which beartype reports as deprecated
            built = list if name == "List" else getattr(typing, name)
        case ast.Subscript(value=origin, slice=ast.Tuple(elts=items)):
            built = _subscript(_build(origin), tuple(_build(item) for item in items))
        case ast.Subscript(value=origin, slice=item):
            built = _subscript(_build(origin), _build(item))
        case ast.BinOp(left=left, op=ast.BitOr(), right=right):
            built = _subscript(typing.Union, (_build(left), _build(right)))
        case _:
            raise _UnknownNameError(ast.unparse(node))
    return built


def _resolve(annotation: ast.expr | None) -> object:
    """Build the type of an annotation of the stub, or keep its text when it names a type that exists only in the stub.

    Returns
    -------
    object
        The type, or the text of the annotation.

    """
    if annotation is None:
        return inspect.Parameter.empty
    try:
        return _build(annotation)
    except _UnknownNameError:
        return ast.unparse(annotation)


def sdk_signature(name: str) -> inspect.Signature:
    """Read the signature of an SDK function from the generated stub.

    Returns
    -------
    inspect.Signature
        The parameters, with their types, and the return type.

    """
    # The sync driver calls the `name_sync` twin of each SDK function as a plain function. A toolchain that writes
    # `async def name_sync` would make that call return a coroutine, and a plain fake would not notice.
    assert not (name.endswith("_sync") and name in _sdk_async_functions()), (
        f"baml_sdk.{name} is async in the generated stub, but ebaml calls it as a plain function."
    )
    node = _sdk_functions().get(name) or _sdk_async_nodes()[name]
    arguments = node.args
    required = len(arguments.args) - len(arguments.defaults)
    parameters = [
        inspect.Parameter(
            arg.arg,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=inspect.Parameter.empty if index < required else None,
            annotation=_resolve(arg.annotation),
        )
        for index, arg in enumerate(arguments.args)
    ]
    parameters += [
        inspect.Parameter(
            arg.arg,
            inspect.Parameter.KEYWORD_ONLY,
            default=inspect.Parameter.empty if default is None else None,
            annotation=_resolve(arg.annotation),
        )
        for arg, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
    ]
    return inspect.Signature(parameters, return_annotation=_resolve(node.returns))


def fake_sdk[T](name: str, fake: Callable[..., T]) -> Callable[..., T | Coroutine[None, None, T]]:
    """Wrap a fake of an SDK function, so that it obeys the signature that ``baml generate`` wrote for the function.

    The fake of an async function returns a coroutine, which the async driver awaits, as it awaits the real function.

    A named parameter of the fake must be a parameter of the function. On each call, the arguments must bind to the
    parameters and fit their types, and the result must fit the return type. A ``baml generate`` that renames a
    parameter or changes a type then fails the tests that use the fake.

    Returns
    -------
    Callable[..., T | Coroutine[None, None, T]]
        The checked fake.

    """
    signature = sdk_signature(name)
    named = {
        parameter.name
        for parameter in inspect.signature(fake).parameters.values()
        if parameter.kind not in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
    }
    unknown = named - set(signature.parameters)
    assert not unknown, f"the fake of {name} has parameters that the SDK function does not have: {sorted(unknown)}"

    def checked(*args: object, **kwargs: object) -> T:
        bound = signature.bind(*args, **kwargs)
        for argument, value in bound.arguments.items():
            hint = signature.parameters[argument].annotation
            assert is_bearable(value, hint), f"{name}: {argument}={value!r} does not fit {hint}"
        result = fake(*args, **kwargs)
        assert is_bearable(result, signature.return_annotation), f"{name} returned {result!r}"
        return result

    if name not in _sdk_async_functions():
        return checked

    # the async driver awaits the reply, so the fake of an async function returns a coroutine, as the real one does
    async def checked_async(*args: object, **kwargs: object) -> T:
        await asyncio.sleep(0)
        return checked(*args, **kwargs)

    return checked_async


def sdk_fields(name: str) -> dict[str, object]:
    """Read the fields of an SDK class from the generated stub.

    Returns
    -------
    dict[str, object]
        The type of each field, by name.

    """
    (node,) = (node for node in _sdk_stub().body if isinstance(node, ast.ClassDef) and node.name == name)
    return {
        item.target.id: _resolve(item.annotation)
        for item in node.body
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
    }


def _atoms(hint: object) -> frozenset[object]:
    origin = typing.get_origin(hint)
    if origin in {typing.Union, types.UnionType}:
        return frozenset().union(*(_atoms(arg) for arg in typing.get_args(hint)))
    if origin is typing.Literal:
        return frozenset(("literal", value) for value in typing.get_args(hint))
    if origin is list:
        # typing.List[X] and list[X] accept the same values
        (item,) = typing.get_args(hint)
        return frozenset({list[item]})
    return frozenset({hint})


def same_type(ours: object, theirs: object) -> bool:
    """Tell whether two type hints accept the same values.

    For example, ``Literal["a", "b"]`` and ``Literal["a"] | Literal["b"]`` are the same type.

    Returns
    -------
    bool
        True if both hints accept the same values.

    """
    return _atoms(ours) == _atoms(theirs)


def _protocol_properties(protocol: type) -> dict[str, object]:
    return {
        name: typing.get_type_hints(member.fget)["return"]
        for name, member in vars(protocol).items()
        if isinstance(member, property) and member.fget is not None
    }


def protocol_mismatches(protocol: type, sdk_class: str, nested: typing.Mapping[type, str]) -> list[str]:
    """Compare the properties of a protocol in ``ebaml`` with the fields of the SDK class that it stands for.

    ``nested`` maps a protocol that a property returns to the SDK class of the field, such as ``Usage`` to
    ``TokenUsage``. The SDK class may have more fields than the protocol reads.

    Returns
    -------
    list[str]
        One line for each property that the SDK class lacks or types differently. The list is empty when they match.

    """
    fields = sdk_fields(sdk_class)
    problems: list[str] = []
    for name, hint in _protocol_properties(protocol).items():
        if name not in fields:
            problems.append(f"{sdk_class} has no field {name}")
        elif isinstance(hint, type) and hint in nested:
            problems += protocol_mismatches(hint, nested[hint], nested)
        elif not same_type(hint, fields[name]):
            problems.append(f"{sdk_class}.{name} is {fields[name]}, the protocol reads {hint}")
    return problems


def call_mismatches(protocol: type, sdk_function: str) -> list[str]:
    """Compare the ``__call__`` of a protocol in ``ebaml`` with the parameters of the SDK function that it stands for.

    The protocol must name each required parameter of the function, with the same type, and no other parameter.

    Returns
    -------
    list[str]
        One line for each parameter that differs. The list is empty when they match.

    """
    hints = typing.get_type_hints(protocol.__call__)
    ours = [name for name in inspect.signature(protocol.__call__).parameters if name != "self"]
    theirs = {
        name: parameter
        for name, parameter in sdk_signature(sdk_function).parameters.items()
        if parameter.default is inspect.Parameter.empty
    }
    problems = [f"{sdk_function} has no parameter {name}" for name in ours if name not in theirs]
    problems += [f"the protocol lacks the parameter {name}" for name in theirs if name not in ours]
    problems += [
        f"{sdk_function}({name}) is {theirs[name].annotation}, the protocol passes {hints[name]}"
        for name in ours
        if name in theirs and not same_type(hints[name], theirs[name].annotation)
    ]
    return problems


def as_frame(data: pd.DataFrame) -> Frame:
    """Wrap a pandas frame as the narwhals frame that ``ModelStore`` takes.

    Returns
    -------
    Frame
        The same rows.

    """
    return nw.from_native(data)  # pyrefly: ignore[no-matching-overload] -- pyrefly rejects every overload of narwhals.from_native for a pandas frame


class UnknownKind(ModelKind):
    """A model kind that no local class registers. It lets a test reach the error for an unknown kind."""

    outputs = ["x"]  # ruff: ignore[mutable-class-default] -- a test double that overrides an abstract property with a plain value
    score_meaning = "x"
    score_axis = "x"

    @override
    def predict(self, scores: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return np.asarray(scores, dtype=np.float64)
