"""Compatibility imports for the original anglesdr module."""

from lsq_iod.initial import anglesdr as anglesdr
from lsq_iod.initial import double_r as double_r
from lsq_iod.initial import doubler as doubler

if __name__ == "__main__":
    from lsq_iod.initial import _reference_example

    _reference_example()
