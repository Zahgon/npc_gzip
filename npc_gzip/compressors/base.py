import os
from types import ModuleType

from npc_gzip.exceptions import InvalidCompressorException


class BaseCompressor:
    """
    Default compressor class that other compressors inherit
    from.

    >>> import gzip

    >>> compressor = BaseCompressor(compressor=gzip)

    >>> example = "Hello there!"
    >>> compressed_length: int = compressor.get_compressed_length(example)
    >>> bits_per_character: float = compressor.get_bits_per_character(example)
    >>> assert isinstance(compressed_length, int)
    >>> assert isinstance(bits_per_character, float)
    """

    def __init__(self, compressor: ModuleType) -> None:
        if not isinstance(compressor, (ModuleType, BaseCompressor)):
            raise InvalidCompressorException(
                f"Not a function passed: {type(compressor)}"
            )
        self.compressor = compressor

    def _open_file(self, filepath: str, as_bytes: bool = False) -> str:
        """
        Helper function that loads and returns the contents
        of a file at `filepath`. Optional `as_bytes` parameter
        will load the file contents with `open(filepath, 'rb')`
        if True.

        Arguments:
            filepath (str): Path to the file to read contents from.
            as_bytes (bool): [Optional] If true, opens the file as bytes.

        Returns:
            str: File contents as a string.
        """
        pass

    def _compress(self, x: str) -> bytes:
        """
        Applies the compression algorithm to `x` and
        returns the results as bytes.

        Arguments:
            x (str): The string you want to compress.

        Returns:
            bytes: The compressed bytes representation of `x`.
        """
        pass

    def get_compressed_length(self, x: str) -> int:
        """
        Calculates the size of `x` once compressed.

        Arguments:
            x (str): String you want to compute the compressed length of.

        Returns:
            int: Length of `x` once compressed.
        """
        pass

    def get_bits_per_character(self, x: str) -> float:
        """
        Returns the compressed size of `x` relative to
        the number of characters in string `x`.

        Arguments:
            x (str): String you want to compute the compressed length per
                     character in.

        Returns:
            float: Length of `x` once compressed divided by the number of
                 characters in `x`.
        """
        pass
