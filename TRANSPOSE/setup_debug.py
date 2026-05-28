from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup
import os
import subprocess
from distutils.command.build_ext import build_ext as _build_ext

class CUDA_build_ext(_build_ext):
    def build_extensions(self):
        _build_ext.build_extensions(self)

    def build_extension(self, ext):
        if ext.sources[0].endswith('.cu'):
            try:
                nvcc = subprocess.check_output(['which', 'nvcc'], stderr=subprocess.STDOUT).decode().strip()
            except:
                nvcc = 'nvcc'

            import pybind11
            import sysconfig

            pybind11_include = pybind11.get_include()
            pybind11_include_user = pybind11.get_include(user=True)
            python_include = sysconfig.get_path('include')

            cmd = [
                nvcc,
                '-O3',
                '-std=c++14',
                '-arch=sm_70',
                '-Xcompiler', '-fPIC',
                '-Xcompiler', '-shared',
                '-I' + pybind11_include,
                '-I' + pybind11_include_user,
                '-I' + python_include,
                ext.sources[0],
                '-o', self.get_ext_fullpath(ext.name),
                '-lcudart',
            ]

            print(f"Compiling CUDA debug extension...")
            print(f"Command: {' '.join(cmd)}")

            try:
                subprocess.check_call(cmd, env=os.environ.copy())
            except subprocess.CalledProcessError as e:
                print(f"Compilation failed.")
                raise
        else:
            _build_ext.build_extension(self, ext)

ext_modules = [
    Pybind11Extension(
        "transpose_debug_pybind",
        ["transpose_debug.cu"],
    ),
]

setup(
    name="transpose_debug_pybind",
    ext_modules=ext_modules,
    cmdclass={"build_ext": CUDA_build_ext},
    zip_safe=False,
)