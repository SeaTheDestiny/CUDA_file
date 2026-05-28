from pybind11.setup_helpers import Pybind11Extension, build_ext
from pybind11 import get_cmake_dir
import pybind11
import os
import subprocess
import sysconfig

class CUDAExtension(Pybind11Extension):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

class CUDA_build_ext(build_ext):
    def build_extensions(self):
        # 检查是否是CUDA文件
        for ext in self.extensions:
            for source in ext.sources:
                if source.endswith('.cu'):
                    # 使用nvcc编译CUDA文件
                    ext.extra_compile_args = [
                        '-O3',
                        '--expt-relaxed-constexpr',
                        '--use_fast_math'
                    ]
                    ext.extra_link_args = ['-lcudart']
        super().build_extensions()
    
    def build_extension(self, ext):
        # 如果是CUDA文件，手动调用nvcc
        cuda_sources = [s for s in ext.sources if s.endswith('.cu')]
        if cuda_sources:
            for source in cuda_sources:
                import tempfile
                import shutil
                
                # 创建临时目录
                temp_dir = tempfile.mkdtemp()
                try:
                    output_dir = os.path.abspath(self.build_lib)
                    os.makedirs(output_dir, exist_ok=True)
                    
                    # 获取nvcc路径
                    nvcc_path = shutil.which('nvcc')
                    if not nvcc_path:
                        raise RuntimeError("nvcc not found. Please ensure CUDA is installed and nvcc is in your PATH.")
                    
                    # 获取Python头文件路径
                    python_include = sysconfig.get_path('include')
                    
                    # 编译命令
                    cmd = [
                        nvcc_path,
                        '-shared',
                        '-Xcompiler', '-fPIC',
                        '-Xcompiler', '-O3',
                        '-O3',
                        '--use_fast_math',
                        '-I', pybind11.get_include(),
                        '-I', python_include,
                        '-I', '/usr/local/cuda/include',
                        '-L', '/usr/local/cuda/lib64',
                        '-lcudart',
                        '-o', os.path.join(output_dir, ext.name + '.so'),
                        source
                    ]
                    
                    print(f"Compiling CUDA extension with nvcc...")
                    print(f"Command: {' '.join(cmd)}")
                    
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    if result.returncode != 0:
                        print("nvcc compilation failed:")
                        print(result.stdout)
                        print(result.stderr)
                        raise RuntimeError("nvcc compilation failed")
                    
                    print(f"Successfully compiled {source}")
                    
                finally:
                    # 清理临时目录
                    shutil.rmtree(temp_dir, ignore_errors=True)
        else:
            super().build_extension(ext)

ext_modules = [
    CUDAExtension(
        "sgemm",
        ["gemm_pybind.cu"],
    ),
]

from setuptools import setup

setup(
    name="sgemm",
    ext_modules=ext_modules,
    cmdclass={'build_ext': CUDA_build_ext},
    zip_safe=False,
    python_requires=">=3.6",
)