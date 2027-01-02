"""Warn the caller of a deprecated name of the public API.

From version 1.0.0, a name of the public API stays for at least one MINOR release after its deprecation, and only a
MAJOR release removes it (``docs/stability.md``). Call ``warn_deprecated`` at the start of the deprecated function, with
literal strings, and add a ``Deprecated`` entry to the changelog that quotes the name.
``tests/unit/ebaml/core/test_deprecation.py`` checks the entry and the release of the removal.
"""

import os
import warnings
from pathlib import Path

# the separator at the end keeps a folder such as ebaml_app of the user out
PACKAGE_DIRECTORY: str = f"{Path(__file__).parents[1]}{os.sep}"
# beartype wraps each function of ebaml in a function that it compiles under a file name with this start
BEARTYPE_WRAPPER_PREFIX: str = "<@beartype("
# attrs compiles the __init__ of each class under a file name with this start, and it calls the validators
ATTRS_METHOD_PREFIX: str = "<attrs generated "


def warn_deprecated(name: str, *, replacement: str, removed_in: str) -> None:
    """Emit a ``DeprecationWarning`` that names the line of the user that used the deprecated name.

    Parameters
    ----------
    name : str
        The deprecated name as a user writes it, for example ``describe_graph`` or ``GraphOptions.mode``.
    replacement : str
        What the user must write instead.
    removed_in : str
        The MAJOR release that removes the name, for example ``2.0.0``.

    Examples
    --------
    >>> import warnings
    >>> from ebaml.core.deprecation import warn_deprecated
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_deprecated("old_name", replacement="new_name", removed_in="2.0.0")
    >>> print(caught[0].message)
    old_name is deprecated and ebaml 2.0.0 removes it. Use new_name instead.

    """
    warnings.warn(
        f"{name} is deprecated and ebaml {removed_in} removes it. Use {replacement} instead.",
        DeprecationWarning,
        skip_file_prefixes=(PACKAGE_DIRECTORY, BEARTYPE_WRAPPER_PREFIX, ATTRS_METHOD_PREFIX),
    )
