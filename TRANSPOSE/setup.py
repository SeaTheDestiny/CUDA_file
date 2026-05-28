from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup
import os
import subprocess
from distutils.command.build_ext import build_ext as _build_ext

# 自定义编译器以支持CUDA
class CUDA_build_ext(_build_ext):
    def build_extensions(self):
        _build_ext.build_extensions(self)

    def build_extension(self, ext):
        if ext.sources[0].endswith('.cu'):
            # 处理.cu文件
            try:
                nvcc = subprocess.check_output(['which', 'nvcc'], stderr=subprocess.STDOUT).decode().strip()
            except:
                nvcc = 'nvcc'

            # 获取包含路径
            import pybind11
            import sysconfig

            pybind11_include = pybind11.get_include()
            pybind11_include_user = pybind11.get_include(user=True)
            python_include = sysconfig.get_path('include')

            # 编译命令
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

            print(f"Compiling CUDA extension...")
            print(f"nvcc: {nvcc}")
            print(f"Python include: {python_include}")
            print(f"Command: {' '.join(cmd)}")

            try:
                subprocess.check_call(cmd, env=os.environ.copy())
            except subprocess.CalledProcessError as e:
                print(f"Compilation failed. Please check the error messages above.")
                raise
        else:
            # 处理普通文件
            _build_ext.build_extension(self, ext)

ext_modules = [
    Pybind11Extension(
        "transpose_pybind",
        ["transpose_wrapper.cu"],
    ),
]

setup(
    name="transpose_pybind",
    ext_modules=ext_modules,
    cmdclass={"build_ext": CUDA_build_ext},
    zip_safe=False,
)