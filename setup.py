from setuptools import Extension, setup
import numpy

setup(ext_modules=[Extension("turb2d._neighbors_at_link",
                             ["turb2d/_neighbors_at_link.c"],
                             include_dirs=[numpy.get_include()])])
