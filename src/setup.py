"""Build the optional original Cython helpers with: python setup.py build_ext --inplace."""

from Cython.Build import cythonize
from setuptools import setup

setup(ext_modules=cythonize("SOFA_cy.pyx", language_level=3))
