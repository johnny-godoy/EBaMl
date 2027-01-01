"""The real datasets of the comparison, downloaded from their public sources.

Each dataset is a row of ``DATASETS``. A download is kept in ``benchmark/comparison/.data/``, and the SHA-256 of its
bytes is checked at each load, so two runs read the same data. The data stays out of the repository, because the
license of a source can forbid a copy.

The label is 1 for the favourable outcome (a good credit risk, a high income, no new offence), so that a recourse plan
always moves a person from 0 to 1.
"""

import csv
import hashlib
import io
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import attrs
import httpx2
import numpy as np
import numpy.typing as npt

from benchmark.comparison.tables import SEED, Table

CACHE_DIR: Path = Path(__file__).resolve().parent / ".data"
TIMEOUT_SECONDS = 120

TALK_TO_MODEL = "https://raw.githubusercontent.com/dylan-slack/TalkToModel/main/data"
# a commit of the repository of the benchmark of Grinsztajn et al. (2022), so that the files cannot change
TABULAR_BENCHMARK = (
    "https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/8d0ff9103525b7e3579b180230fddb3186258301"
)
# the regression tasks of that benchmark that the suites read, with the SHA-256 of each file
TASKS: Mapping[str, str] = {
    "reg_num/Bike_Sharing_Demand": "b2937bf530822ac4c64189e2e401e1e3dd11636243f7d971bac265f7402a9237",
    "reg_num/abalone": "5c61a3fb40d36dc0f61a20ac84c1d03b4974ab29183ef16bfcaabc2b10bdcbbd",
    "reg_num/house_sales": "4716a05f7dc26511d5a4675a467943e8dd67e547b64c4ac36b1b4dfbdb47ce00",
    "reg_num/wine_quality": "676ad3f1ff02fa4dc26d43d4af84a6dc165fd1801742f7db1ec706fcaa77acb2",
}


class ChecksumError(RuntimeError):
    """A download differs from the file that the results were computed from."""


@attrs.frozen
class Source:
    """Where a dataset comes from.

    Attributes
    ----------
    url: str
        The address of the file.
    sha256: str
        The SHA-256 of the bytes that the benchmark reads.
    parse: Callable[[bytes], Table]
        The function that makes the table from the bytes.
    first_bytes: int | None
        How many bytes to read from the start of a large file. ``None`` reads the whole file.

    """

    url: str
    sha256: str
    parse: Callable[[bytes], Table]
    first_bytes: int | None = None


def _records(text: str, names: Sequence[str] | None = None, delimiter: str = ",") -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text), fieldnames=names, delimiter=delimiter, skipinitialspace=True)
    # DictReader gives None for a cell that a truncated last line lacks
    return [row for row in reader if all(value is not None for value in row.values())]


def _table(
    records: Sequence[Mapping[str, str]],
    label: Sequence[int],
    *,
    continuous: Sequence[str],
    nominal: Sequence[str],
    immutable: Sequence[str] = (),
) -> Table:
    columns = [
        np.array([float(row[name]) for row in records], dtype=object)
        if name in continuous
        else np.array([row[name] for row in records], dtype=object)
        for name in (*continuous, *nominal)
    ]
    return Table(
        names=[*continuous, *nominal],
        rows=np.column_stack(columns),
        labels=np.array(label, dtype=int),
        nominal=list(nominal),
        immutable=list(immutable),
    )


def _member(content: bytes, name: str) -> str:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        return archive.read(name).decode()


def _parse_german(content: bytes) -> Table:
    names = [
        "checking_account",
        "duration",
        "credit_history",
        "purpose",
        "credit_amount",
        "savings",
        "employment",
        "installment_rate",
        "personal_status",
        "guarantors",
        "residence_since",
        "property",
        "age",
        "other_installments",
        "housing",
        "existing_credits",
        "job",
        "dependents",
        "telephone",
        "foreign_worker",
        "label",
    ]
    records = _records(_member(content, "german.data"), names, " ")
    continuous = ["duration", "credit_amount", "installment_rate", "residence_since", "age", "existing_credits"]
    continuous.append("dependents")
    return _table(
        records,
        [int(row["label"] == "1") for row in records],
        continuous=continuous,
        nominal=[name for name in names[:-1] if name not in continuous],
        immutable=["age", "personal_status", "foreign_worker", "credit_history"],
    )


def _parse_adult(content: bytes) -> Table:
    names = [
        "age",
        "workclass",
        "weight",
        "education",
        "education_years",
        "marital_status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital_gain",
        "capital_loss",
        "hours_per_week",
        "native_country",
        "label",
    ]
    records = _records(_member(content, "adult.data"), names)
    return _table(
        records,
        [int(row["label"] == ">50K") for row in records],
        # the weight is a survey weight and not a property of the person, and the years repeat the education
        continuous=["age", "capital_gain", "capital_loss", "hours_per_week"],
        nominal=[
            "workclass",
            "education",
            "marital_status",
            "occupation",
            "relationship",
            "race",
            "sex",
            "native_country",
        ],
        immutable=["age", "race", "sex", "native_country"],
    )


def _parse_lending_club(content: bytes) -> Table:
    continuous = [
        "loan_amnt",
        "int_rate",
        "installment",
        "annual_inc",
        "dti",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
        "mort_acc",
    ]
    nominal = [
        "term",
        "sub_grade",
        "emp_length",
        "home_ownership",
        "verification_status",
        "purpose",
        "application_type",
    ]
    text = content.decode("utf-8", errors="ignore")
    # the benchmark reads the start of the file, so the last line can be cut
    records = [
        row
        for row in _records(text[: text.rfind("\n")])
        if all(row[name] for name in (*continuous, *nominal)) and row["loan_status"]
    ]
    paid = np.array([row["loan_status"] == "Fully Paid" for row in records])
    # four loans of five are paid back, so a model of the raw rows accepts almost everyone and leaves nobody to help
    kept = np.random.default_rng(SEED).permutation(np.flatnonzero(paid))[: int(np.sum(~paid))]
    positions = np.sort(np.concatenate([kept, np.flatnonzero(~paid)])).tolist()
    return _table(
        [records[position] for position in positions],
        [int(paid[position]) for position in positions],
        continuous=continuous,
        nominal=nominal,
        immutable=["emp_length", "pub_rec", "total_acc"],
    )


def _numeric(label: str, *, favourable: str, immutable: Sequence[str] = ()) -> Callable[[bytes], Table]:
    """Make the parser of a file whose columns are all numbers.

    Parameters
    ----------
    label: str
        The column of the label.
    favourable: str
        The text of the favourable outcome.
    immutable: Sequence[str]
        The features that a person cannot change.

    Returns
    -------
    Callable[[bytes], Table]
        The parser.

    """

    def parse(content: bytes) -> Table:
        records = _records(content.decode())
        names = [name for name in records[0] if name != label]
        return _table(
            records,
            [int(row[label] == favourable) for row in records],
            continuous=names,
            nominal=[],
            immutable=immutable,
        )

    return parse


# HELOC codes a missing record as -9, -8 or -7, and each real value is at least 0
LEAST_REAL_VALUE = {"heloc": 0.0}


def _parse_heloc(content: bytes) -> Table:
    table = _numeric("RiskPerformance", favourable="1", immutable=["MSinceOldestTradeOpen"])(content)
    # -9 marks a person with no record at the credit bureau, so the row holds no information
    known: npt.NDArray[np.bool_] = table.rows[:, 0].astype(float) != -9  # ruff: ignore[magic-value-comparison] -- the code of the data source
    return attrs.evolve(table, rows=table.rows[known], labels=table.labels[known])


def _parse_compas(content: bytes) -> Table:
    # the filters of ProPublica for a charge that belongs to the arrest
    limit_days = 30
    records = [
        row
        for row in _records(content.decode())
        if row["days_b_screening_arrest"]
        and abs(float(row["days_b_screening_arrest"])) <= limit_days
        and row["is_recid"] != "-1"
        and row["c_charge_degree"] != "O"
    ]
    return _table(
        records,
        [int(row["two_year_recid"] == "0") for row in records],
        continuous=["age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count"],
        nominal=["sex", "race", "c_charge_degree"],
        immutable=["age", "sex", "race"],
    )


DATASETS: Mapping[str, Source] = {
    "german": Source(
        "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip",
        "e12d9d5def6845c0622634a1cd2ab87fa470668c4298f1ec52a4e403376a435b",
        _parse_german,
    ),
    "adult": Source(
        "https://archive.ics.uci.edu/static/public/2/adult.zip",
        "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
        _parse_adult,
    ),
    "lending-club": Source(
        "https://huggingface.co/datasets/ghty123/lending_club_loan_dataset/resolve/main/lending_club_loan_two.csv",
        "6891be3d31dcd46a3f20bd9275bca815938ef1b499a0070d7edb2d8437f958b0",
        _parse_lending_club,
        first_bytes=8_000_000,
    ),
    "taiwan": Source(
        f"{TABULAR_BENCHMARK}/clf_num/default-of-credit-card-clients.csv",
        "186ec333a9d81da4f62d66ff5ea17e1fa8dcf14b0e95be94fe95c04af3502c5f",
        _numeric("y", favourable="0"),
    ),
    "heloc": Source(
        f"{TABULAR_BENCHMARK}/clf_num/heloc.csv",
        "656c893ddc6447de22786db47ce79530ac607c772b326f396bb11768ef25cd91",
        _parse_heloc,
    ),
    "compas": Source(
        "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv",
        "c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d",
        _parse_compas,
    ),
    "diabetes": Source(
        f"{TALK_TO_MODEL}/diabetes.csv",
        "f526eb18d688d8adfe009935a81e893c7afb16fbc6eed1f0e38f4403eaa3b5a0",
        _numeric("y", favourable="0", immutable=["Age", "Pregnancies", "DiabetesPedigreeFunction"]),
    ),
}


def _download(url: str, first_bytes: int | None) -> bytes:
    headers = {} if first_bytes is None else {"Range": f"bytes=0-{first_bytes - 1}"}
    response = httpx2.get(url, headers=headers, follow_redirects=True, timeout=TIMEOUT_SECONDS)
    return response.raise_for_status().content


def read_source(
    name: str,
    url: str,
    sha256: str,
    *,
    first_bytes: int | None = None,
    cache_dir: Path = CACHE_DIR,
) -> bytes:
    """Read the bytes of a dataset from the cache, or download them once.

    Parameters
    ----------
    name: str
        The name of the file in the cache.
    url: str
        The address.
    sha256: str
        The checksum of the bytes.
    first_bytes: int | None
        How much of the file to download, or ``None`` for all of it.
    cache_dir: Path
        The directory of the downloads.

    Returns
    -------
    bytes
        The bytes.

    Raises
    ------
    ChecksumError
        If the bytes are not the bytes that the results come from.

    """
    path = cache_dir / name
    content = path.read_bytes() if path.exists() else _download(url, first_bytes)
    digest = hashlib.sha256(content).hexdigest()
    if digest != sha256:
        msg = f"{url} has the SHA-256 {digest}, not {sha256}. The source changed, or the file is cut."
        raise ChecksumError(msg)
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return content


def load(name: str) -> Table:
    """Load a dataset.

    Parameters
    ----------
    name: str
        A key of ``DATASETS``.

    Returns
    -------
    Table
        The table.

    """
    source = DATASETS[name]
    return source.parse(read_source(name, source.url, source.sha256, first_bytes=source.first_bytes))


@attrs.frozen
class Data:
    """The numbers of a task, and the names of its features."""

    rows: npt.NDArray[np.float64]
    target: npt.NDArray[np.float64]
    names: list[str]


def read_task(task: str) -> Data:
    """Read a regression file of the tabular benchmark. The last column is the target.

    Parameters
    ----------
    task: str
        A key of ``TASKS``.

    Returns
    -------
    Data
        The features and the target.

    """
    text = read_source(f"tabular-{task.replace('/', '-')}", f"{TABULAR_BENCHMARK}/{task}.csv", TASKS[task]).decode()
    header, *lines = csv.reader(io.StringIO(text))
    values = np.array(lines, dtype=float)
    return Data(values[:, :-1], values[:, -1], header[:-1])
