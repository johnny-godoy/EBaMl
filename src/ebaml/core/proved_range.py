"""The size of the numbers that the proofs of the kernels cover, and what ``EBAML_UNPROVEN_INPUTS`` does outside it.

The refinement theorems of the threshold search (K3, K4) and of the check of a cover (K7) assume that no number of the
run is larger than ``2^1000``. The kernels keep below that bound for inputs of at most ``2^900`` in size. A number that
is finite but larger is outside the proved range. ``EBAML_UNPROVEN_INPUTS=warn`` lets a kernel that returns a
certificate run on such a number. It emits an ``UnprovenInputWarning``, and the caller sets the certificate to false,
so that no result claims a guarantee that no proof covers.

A number that is not finite stays an error in every mode, because the answer of a kernel on ``nan`` or ``inf`` says
nothing. The checks of the shape of the inputs, and the checks of ``rust/guards`` that keep each read inside its array,
never depend on the setting.
"""

import warnings

import numpy as np
import numpy.typing as npt

from ebaml.core.exceptions import UnprovenInputWarning, UnsupportedModelError
from ebaml.core.settings import UnprovenInputs, read_settings

LARGEST_INPUT = 2.0**900


def numbers_in_proved_range(numbers: npt.NDArray[np.float64], message: str, *, certified: bool) -> bool:
    """Check that the numbers of a kernel input are finite and inside the proved range.

    Parameters
    ----------
    numbers: npt.NDArray[np.float64]
        The numbers to check.
    message: str
        The error message for a number that is not finite or is larger than ``LARGEST_INPUT``.
    certified: bool
        Whether the result of the kernel has a certificate that can say "no proof". Only then can
        ``EBAML_UNPROVEN_INPUTS=warn`` allow a number outside the proved range.

    Returns
    -------
    bool
        ``True`` if every number is inside the proved range. ``False`` if a number is outside it and the setting allows
        the run. The caller must then give its result no certificate.

    Raises
    ------
    UnsupportedModelError
        If a number is not finite, or is outside the proved range and the setting or the kernel does not allow the run.

    """
    if not np.all(np.isfinite(numbers)):
        raise UnsupportedModelError(message)
    if np.all(np.abs(numbers) <= LARGEST_INPUT):
        return True
    if not (certified and read_settings().unproven_inputs is UnprovenInputs.WARN):
        raise UnsupportedModelError(message)
    warnings.warn(
        UnprovenInputWarning(f"{message} The kernel runs anyway, and its result has no certificate."),
        stacklevel=3,
    )
    return False
