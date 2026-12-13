# Tests of the rules in ebaml.yml. A comment that starts with the word ruleid marks a line that must match.
import itertools

import narwhals as nw
import numpy as np


def is_pandas(frame):
    # ruleid: ebaml-no-frame-type-branches
    return isinstance(frame, pd.DataFrame)


def is_polars(frame):
    # ruleid: ebaml-no-frame-type-branches
    return isinstance(frame, pl.DataFrame)


def column_names(frame):
    # ok: ebaml-no-frame-type-branches
    return nw.from_native(frame).columns



# ruleid: ebaml-no-kwargs-bag
def bag(**options):
    return options


# ok: ebaml-no-kwargs-bag
def named(a, *, b=1):
    return a, b


def chain(x):
    # ruleid: ebaml-no-elif-chain-on-one-value
    if x == 1:
        return "a"
    elif x == 2:
        return "b"
    elif x == 3:
        return "c"
    return "d"


def two_cases(x):
    # ok: ebaml-no-elif-chain-on-one-value
    if x == 1:
        return "a"
    elif x == 2:
        return "b"
    return "c"


class Base:
    def method(self):
        # ruleid: ebaml-no-not-implemented-stub
        raise NotImplementedError


def reads(path):
    # ruleid: ebaml-domain-does-no-io
    return path.read_text()


def shows(x):
    # ruleid: ebaml-domain-does-no-io
    print(x)


# ruleid: ebaml-no-manual-beartype
@beartype
def decorated(x):
    return x


def bare_error(x):
    if x < 0:
        # ruleid: ebaml-no-bare-value-error
        raise ValueError("negative")
    if x > 9:
        # ruleid: ebaml-no-bare-value-error
        raise ValueError("large") from None
    # ruleid: ebaml-no-bare-value-error
    raise ValueError


def own_error(x):
    if x < 0:
        # ok: ebaml-no-bare-value-error
        raise OptionRangeError("negative")
    try:
        return int(x)
    except ValueError:
        # ok: ebaml-no-bare-value-error
        raise


def fakes(monkeypatch, counted):
    # ruleid: ebaml-sdk-fake-is-checked
    monkeypatch.setattr(baml_sdk, "summarize_ebm", lambda **_kw: counted)
    # ruleid: ebaml-sdk-fake-is-checked
    monkeypatch.setattr(baml_sdk, "summarize_ebm", fake_sdk("describe_graph_cot", returning(counted)))
    # ok: ebaml-sdk-fake-is-checked
    monkeypatch.setattr(baml_sdk, "summarize_ebm", fake_sdk("summarize_ebm", returning(counted)))


@pytest.fixture(scope="module")
def directly_fitted_ebm(data, target):
    # ruleid: ebaml-shared-fixture-fits-through-cache
    return ExplainableBoostingClassifier(interactions=0).fit(data, target)


@pytest.fixture
def cached_ebm(data, target, fit_ebm):
    # ok: ebaml-shared-fixture-fits-through-cache
    return fit_ebm(data, target, interactions=0, random_state=0)


@pytest.fixture(scope="session")
def fit_ebm():
    def fit(data, target):
        # ok: ebaml-shared-fixture-fits-through-cache
        return ExplainableBoostingClassifier().fit(data, target)

    return fit


# ruleid: ebaml-return-attrs-not-container
def returns_dict(x) -> dict[str, float]:
    return {"a": x}


# ruleid: ebaml-return-attrs-not-container
def returns_tuple(x) -> tuple[str, float]:
    return ("a", x)


# ruleid: ebaml-return-attrs-not-container
def returns_list_of_tuples(x) -> list[tuple[float, str]]:
    return [(x, "a")]


# ruleid: ebaml-return-attrs-not-container
def returns_list_of_dicts(x) -> list[dict[str, float]]:
    return [{"a": x}]


# ok: ebaml-return-attrs-not-container
def returns_attrs(x) -> Fields:
    return Fields(x)


# ok: ebaml-return-attrs-not-container
def returns_homogeneous_tuple(x) -> tuple[float, ...]:
    return (x,)


# ok: ebaml-return-attrs-not-container
def returns_list(x) -> list[float]:
    return [x]


# ok: ebaml-return-attrs-not-container
def returns_suppressed(x) -> dict[str, float]:  # nosemgrep: ebaml-return-attrs-not-container -- test of the opt-out
    return {"a": x}


# ruleid: ebaml-asdict-recurse-false
copy_nested = Fields(**attrs.asdict(fields))

# ok: ebaml-asdict-recurse-false
copy_flat = Fields(**attrs.asdict(fields, recurse=False))


# ruleid: ebaml-no-object-type
def takes_object(value: object) -> str:
    return str(value)


# ruleid: ebaml-no-object-type
def returns_object(value: str) -> object:
    return value


# ruleid: ebaml-no-object-type
def takes_nested_object(values: Mapping[str, list[object]]) -> int:
    return len(values)


# ruleid: ebaml-no-object-type
def takes_object_union(value: str | object = "a") -> str:
    return str(value)


class Holder:
    # ruleid: ebaml-no-object-type
    labels: tuple[object, ...]


# ruleid: ebaml-no-object-type
type Loose = list[object]


# ruleid: ebaml-no-object-type
def takes_object_args(*values: object) -> int:
    return len(values)


# ruleid: ebaml-no-object-type, ebaml-no-kwargs-bag
def takes_object_kwargs(**values: object) -> int:
    return len(values)


# ruleid: ebaml-no-object-type
def takes_string_object(values: "list[object]") -> int:
    return len(values)


# ok: ebaml-no-object-type
def takes_string_named(values: "list[objects]") -> int:
    return len(values)


def takes_object_in_a_long_signature(
    first: str,
    # ruleid: ebaml-no-object-type
    second: object,
) -> str:
    return first


def suppresses_in_a_long_signature(
    first: str,
    # ok: ebaml-no-object-type
    second: object,  # nosemgrep: ebaml-no-object-type -- test of the opt-out on the line of the hint
) -> str:
    return first


# ok: ebaml-no-object-type
def takes_named(value: str | float | None) -> str:
    return str(value)


# ok: ebaml-no-object-type
def calls_object() -> object_count:
    return isinstance(1, object)


# ok: ebaml-no-object-type
def takes_suppressed(value: object) -> str:  # nosemgrep: ebaml-no-object-type -- test of the opt-out
    return str(value)


def checks_concrete(value, other):
    # ruleid: ebaml-isinstance-abstract-type
    a = isinstance(value, dict)
    # ruleid: ebaml-isinstance-abstract-type
    b = isinstance(value, (str, list))
    # ruleid: ebaml-isinstance-abstract-type
    c = isinstance(value, str | frozenset)
    # ruleid: ebaml-isinstance-abstract-type
    d = issubclass(type(value), set)
    # ruleid: ebaml-isinstance-abstract-type
    e = type(other) is dict
    # ruleid: ebaml-isinstance-abstract-type
    f = type(other) in (list, tuple)
    # ruleid: ebaml-isinstance-abstract-type
    g = other.__class__ is set
    # ruleid: ebaml-isinstance-abstract-type
    h = type(other).__name__ == "dict"
    # ruleid: ebaml-isinstance-abstract-type
    i = other.__class__.__name__ in ("list", "str")
    # ruleid: ebaml-isinstance-abstract-type
    j = is_bearable(value, dict[str, int])
    # ruleid: ebaml-isinstance-abstract-type
    k = beartype.door.die_if_unbearable(value, list[str])
    return a, b, c, d, e, f, g, h, i, j, k


def checks_abstract(value, other):
    # ok: ebaml-isinstance-abstract-type
    a = isinstance(value, Mapping)
    # ok: ebaml-isinstance-abstract-type
    b = isinstance(value, (str, collections.abc.Set))
    # ok: ebaml-isinstance-abstract-type
    c = isinstance(value, OrderedDict | tuple)
    # ok: ebaml-isinstance-abstract-type
    d = isinstance(other, typing.Sequence)
    # ok: ebaml-isinstance-abstract-type
    e = type(other).__name__ == "dictionary"
    # ok: ebaml-isinstance-abstract-type
    f = is_bearable(value, Mapping[str, int])
    return a, b, c, d, e, f


def matches_concrete(value):
    match value:
        # ruleid: ebaml-isinstance-abstract-type, ebaml-polymorphism-not-type-branches
        case dict():
            return 1
        # ruleid: ebaml-isinstance-abstract-type
        case str() | list():
            return 2
    return 0


def matches_abstract(value):
    match value:
        # ok: ebaml-isinstance-abstract-type
        case {"a": a}:
            return a
        # ok: ebaml-isinstance-abstract-type
        case [first, *_]:
            return first
        # ok: ebaml-isinstance-abstract-type
        case str(text) if text in list(KNOWN):
            return text
    return 0


def branches_with_elif(shape):
    # ruleid: ebaml-polymorphism-not-type-branches
    if isinstance(shape, Circle):
        return shape.radius
    elif isinstance(shape, Square):
        return shape.side
    return 0


def branches_with_returns(shape):
    # ruleid: ebaml-polymorphism-not-type-branches
    if isinstance(shape, Circle):
        return shape.radius
    size = 0
    if isinstance(shape, Square):
        size = shape.side
    return size


def branches_on_type_is(shape):
    # ruleid: ebaml-polymorphism-not-type-branches
    if type(shape) is Circle:
        return shape.radius
    elif shape.__class__ == Square:
        return shape.side
    return 0


def branches_on_names(shape):
    # ruleid: ebaml-polymorphism-not-type-branches
    if type(shape).__name__ == "Circle":
        return shape.radius
    if type(shape) in (Square, Rectangle):
        return shape.side
    return 0


def branches_on_attributes(shape):
    # ruleid: ebaml-polymorphism-not-type-branches
    if hasattr(shape, "radius") and shape.radius:
        return shape.radius
    elif hasattr(shape, "side"):
        return shape.side
    return 0


def branches_on_two_values(left, right):
    # ok: ebaml-polymorphism-not-type-branches
    if type(left) is Circle:
        return left.radius
    if hasattr(right, "side"):
        return right.side
    return 0


def branches_with_match(shape):
    match shape:
        # ruleid: ebaml-polymorphism-not-type-branches
        case Circle():
            return shape.radius
        case Square(side=side):
            return side
    return 0


def narrows_a_record(value):
    # ok: ebaml-polymorphism-not-type-branches
    if isinstance(value, str):  # nosemgrep: ebaml-polymorphism-not-type-branches -- test of the opt-out
        return value
    elif isinstance(value, float):
        return str(value)
    return ""


def tells(shape):
    # ok: ebaml-polymorphism-not-type-branches
    return shape.size()


def narrows_once(selected):
    # ok: ebaml-polymorphism-not-type-branches
    if isinstance(selected, str):
        raise InvalidOptionError(selected)
    return list(selected)


def narrows_two_values(left, right):
    # ok: ebaml-polymorphism-not-type-branches
    if isinstance(left, str):
        return left
    if isinstance(right, str):
        return right
    return ""


def matches_values(kind):
    # ok: ebaml-polymorphism-not-type-branches
    match kind:
        case "a":
            return 1
        case "b":
            return 2
    return 0


def loads_a_joblib_file(path):
    # ruleid: ebaml-files-are-read-only-in-model-store
    return joblib.load(path)


def loads_a_pickle(handle):
    # ruleid: ebaml-files-are-read-only-in-model-store
    return pickle.load(handle)


def loads_a_skops_file(path):
    # ruleid: ebaml-files-are-read-only-in-model-store
    return skops.io.load(path)


def reads_a_csv_file(path):
    # ruleid: ebaml-files-are-read-only-in-model-store
    return pl.read_csv(path)


def dumps_a_skops_file(model, path):
    # ok: ebaml-files-are-read-only-in-model-store
    skops.io.dump(model, path)


def poll(client):
    # ruleid: ebaml-no-sleep-loop
    while True:
        if client.ready():
            return client.result()
        time.sleep(1)


async def poll_async(client):
    # ruleid: ebaml-no-sleep-loop
    while True:
        if await client.ready():
            return await client.result()
        await anyio.sleep(1)


def consume(queue):
    # ok: ebaml-no-sleep-loop
    while True:
        item = queue.get()
        if item is None:
            return
        handle(item)


async def fan_out(first, second):
    # ruleid: ebaml-structured-concurrency
    await asyncio.gather(first(), second())
    # ruleid: ebaml-structured-concurrency
    asyncio.create_task(first())
    # ok: ebaml-structured-concurrency
    async with anyio.create_task_group() as group:
        group.start_soon(first)


def loads_with_trust(path, types):
    # ruleid: ebaml-skops-load-trusted-true, ebaml-files-are-read-only-in-model-store
    first = skops.io.load(path, trusted=True)
    # ruleid: ebaml-skops-load-trusted-true
    second = sio.load(path, trusted=True)
    # ok: ebaml-skops-load-trusted-true
    third = sio.load(path, trusted=types)
    return first, second, third


def indexes_by_range_len(items, names):
    # ruleid: ebaml-no-range-len
    for index in range(len(items)):
        names.append(items[index])
    # ruleid: ebaml-no-range-len
    tail = [items[index] for index in range(1, len(items))]
    # ok: ebaml-no-range-len
    for position, item in enumerate(items):
        names.append((position, item))
    # ok: ebaml-no-range-len
    size_range = range(len(items) + 1)
    # ok: ebaml-no-range-len
    pairs = list(zip(items, names, strict=True))
    return tail, size_range, pairs


def loops_over_numpy(scores: np.ndarray, rows: list[float]):
    total = 0.0
    # ruleid: ebaml-numpy-loop-needs-reason
    for score in scores:
        total += score
    # ruleid: ebaml-numpy-loop-needs-reason
    for position, score in enumerate(scores):
        total += position * score
    # ruleid: ebaml-numpy-loop-needs-reason
    for step in np.linspace(0, 1, 5):
        total += step
    # ruleid: ebaml-numpy-loop-needs-reason
    for position in range(scores.shape[0]):
        total += position
    # ruleid: ebaml-numpy-loop-needs-reason
    for position in range(scores.size):
        total += position
    # ruleid: ebaml-numpy-loop-needs-reason
    doubled = [score * 2 for score in scores]
    # ok: ebaml-numpy-loop-needs-reason
    for row in rows:
        total += row
    # ok: ebaml-numpy-loop-needs-reason
    summed = np.sum(scores)
    # ok: ebaml-numpy-loop-needs-reason
    for score in scores:  # nosemgrep: ebaml-numpy-loop-needs-reason -- each step uses the total of the step before
        total = total * score
    return total, doubled, summed



def nested_loops(audiences, levels, rows, pairs, names):
    found = []
    # ruleid: ebaml-nested-loop-use-product
    for audience in audiences:
        for level in levels:
            found.append((audience, level))
    # ruleid: ebaml-nested-loop-use-product
    for name, _ in pairs:
        for level in levels:
            found.append((name, level))
    # ruleid: ebaml-nested-loop-use-product
    grid = [(audience, level) for audience in audiences for level in levels]
    # ruleid: ebaml-nested-loop-use-product
    flags = {audience: level for audience in audiences for level in levels if level}
    # ruleid: ebaml-nested-loop-use-product
    hits = any(audience == level for audience in audiences for level in (levels[0], levels[1]))
    # ok: ebaml-nested-loop-use-product
    for row in rows:
        for cell in row:
            found.append(cell)
    # ok: ebaml-nested-loop-use-product
    for name, row in pairs:
        for cell in row:
            found.append((name, cell))
    # ok: ebaml-nested-loop-use-product
    for directory in names:
        for path in (directory / "src").rglob("*.py"):
            found.append(path)
    # ok: ebaml-nested-loop-use-product
    for audience in audiences:
        found.append(audience)
        for level in levels:
            found.append(level)
    # ok: ebaml-nested-loop-use-product
    for audience in audiences:
        for level in levels:
            if level == audience:
                break
    # ok: ebaml-nested-loop-use-product
    cells = [cell for row in rows for cell in row]
    # ok: ebaml-nested-loop-use-product
    lengths = sum(len(cell) for row in rows for cell in row)
    # ok: ebaml-nested-loop-use-product
    paths = {path for directory in names for path in (directory / "src").rglob("*.py") if path}
    # ok: ebaml-nested-loop-use-product
    for audience, level in itertools.product(audiences, levels):
        found.append((audience, level))
    return found, grid, flags, hits, cells, lengths, paths


def shifted_slices(edges, weights):
    # ruleid: ebaml-pairwise-not-shifted-slice
    spans = list(zip(edges, edges[1:], weights, strict=False))
    # ruleid: ebaml-pairwise-not-shifted-slice
    widths = [right - left for left, right in zip(edges[:-1], edges[1:], strict=True)]
    # ok: ebaml-pairwise-not-shifted-slice
    paired = list(zip(itertools.pairwise(edges), weights, strict=True))
    # ok: ebaml-pairwise-not-shifted-slice
    tails = list(zip(edges[1:], weights[1:], strict=True))
    return spans, widths, paired, tails


def index_pairs(items, count):
    found = []
    # ruleid: ebaml-index-pairs-use-combinations
    for first in range(count):
        for second in range(first + 1, count):
            found.append((items[first], items[second]))
    # ruleid: ebaml-index-pairs-use-combinations
    pairs = [(first, second) for first in range(count) for second in range(first + 1, count)]
    # ok: ebaml-index-pairs-use-combinations
    for first, second in itertools.combinations(items, 2):
        found.append((first, second))
    return found, pairs


def chunks(items, size):
    found = []
    # ruleid: ebaml-chunks-use-batched
    for start in range(0, len(items), size):
        found.append(items[start : start + size])
    # ruleid: ebaml-chunks-use-batched
    parts = [items[start : start + size] for start in range(0, len(items), size)]
    # ok: ebaml-chunks-use-batched
    batches = list(itertools.batched(items, size))
    return found, parts, batches


class Compared:
    feature_type: str
    name: str


def compare_attribute_to_text(view):
    # ruleid: ebaml-enum-not-string-compare
    return view.feature_type == "continuous"


def compare_attribute_to_texts(row):
    # ruleid: ebaml-enum-not-string-compare
    return row.kind in ("edit", "save")


def not_equal_attribute_to_text(edit):
    # ruleid: ebaml-enum-not-string-compare
    return edit.direction != "auto"


def match_attribute_on_text(budget):
    # ruleid: ebaml-enum-not-string-compare
    match budget.status:
        case "ok":
            return 1
    return 0


def compare_attribute_to_member(view):
    # ok: ebaml-enum-not-string-compare
    return view.feature_type is FeatureType.CONTINUOUS


def compare_other_attribute_to_text(record):
    # ok: ebaml-enum-not-string-compare
    return record.name == "detail"


# ruleid: ebaml-no-literal-string-type
Choice = Literal["increasing", "decreasing"]

# ok: ebaml-no-literal-string-type
Count = int | None

# ruleid: ebaml-no-literal-string-type
OneChoice = Literal["auto"]


# ruleid: ebaml-use-pathlike-alias
def takes_long_path(path: str | os.PathLike[str]) -> str:
    return str(path)


# ok: ebaml-use-pathlike-alias
def takes_path_alias(path: PathLike) -> str:
    return str(path)


def calls_a_kernel_directly():
    # ruleid: ebaml-kernels-only-through-the-binding
    from ebaml.core import _kernels

    return _kernels


def calls_a_kernel_through_the_binding():
    # ok: ebaml-kernels-only-through-the-binding
    from ebaml.core import kernels

    return kernels
