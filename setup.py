"""Tag wheels for the bundled native liquid solver."""
import platform
import sys

from setuptools import Distribution, setup


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        # The extension is prebuilt and shipped as package data.
        return True


if sys.platform != "linux" or platform.machine() != "x86_64":
    raise RuntimeError("The bundled AutoBio meshplane solver requires Linux x86-64.")

setup(distclass=NativeDistribution)
