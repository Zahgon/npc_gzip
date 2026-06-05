from typing import Sequence

import numpy as np

from npc_gzip.exceptions import CompressedValuesEqualZero, InvalidShapeException


class Distance:
    """
    Used to calculate the distance between compressed
    objects. Typical usage is your training data as
    `compressed_values_a`, the data you want to predict
    on as `compressed_values_b` and the two values
    concatenated then compressed as `compressed_values_ab`.

    >>> import random

    >>> a = random.random()
    >>> b = random.random()
    >>> ab = random.random()

    >>> distance = Distance(a, b, ab)
    >>> ncd: float = distance._ncd(a, b, ab)
    >>> cdm: float = distance._cdm(a, b, ab)
    >>> clm: float = distance._clm(a, b, ab)
    >>> mse: float = distance._mse(a, b)

    >>> assert isinstance(ncd, float)
    >>> assert isinstance(cdm, float)
    >>> assert isinstance(clm, float)
    >>> assert isinstance(mse, float)

    >>> a = np.random.rand(3, 10)
    >>> b = np.random.rand(3, 10)
    >>> ab = np.random.rand(3, 10)

    >>> distance = Distance(a, b, ab)

    >>> ncd: np.ndarray = distance.ncd
    >>> cdm: np.ndarray = distance.cdm
    >>> clm: np.ndarray = distance.clm
    >>> mse: np.ndarray = distance.mse

    >>> assert isinstance(ncd, np.ndarray)
    >>> assert isinstance(cdm, np.ndarray)
    >>> assert isinstance(clm, np.ndarray)
    >>> assert isinstance(mse, np.ndarray)
    """

    def __init__(
        self,
        compressed_values_a: Sequence,
        compressed_values_b: Sequence,
        compressed_values_ab: Sequence,
    ) -> None:
        if not isinstance(compressed_values_a, np.ndarray):
            compressed_values_a = np.array(compressed_values_a)

        if not isinstance(compressed_values_b, np.ndarray):
            compressed_values_b = np.array(compressed_values_b)

        if not isinstance(compressed_values_ab, np.ndarray):
            compressed_values_ab = np.array(compressed_values_ab)

        if (
            compressed_values_a.shape
            == compressed_values_b.shape
            == compressed_values_ab.shape
        ):
            self.compressed_values_a = compressed_values_a
            self.compressed_values_b = compressed_values_b
            self.compressed_values_ab = compressed_values_ab
        else:
            raise InvalidShapeException(
                compressed_values_a,
                compressed_values_b,
                compressed_values_ab,
                function_name="Distance.__init__",
            )




    def _mse(
        self,
        compressed_value_a: Sequence,
        compressed_value_b: Sequence,
    ) -> np.ndarray:
        """
        Computes the mean squared error between two
        values.

        """
        pass

    @property
    def ncd(self) -> np.ndarray:
        """
        A numpy vectorized form of self._ncd.

        """
        pass

    @property
    def cdm(self) -> np.ndarray:
        """
        A numpy vectorized form of self._cdm.

        """
        pass

    @property
    def clm(self) -> np.ndarray:
        """
        A numpy vectorized form of self._clm.

        """
        pass

    @property
    def mse(self) -> np.ndarray:
        """
        A numpy vectorized form of self._mse.

        """
        pass
