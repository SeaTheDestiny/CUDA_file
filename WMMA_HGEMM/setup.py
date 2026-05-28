from pybind11.setup_helpers import Pybind11Extension, build_ext
import pybind11
import os
import shutil
import subprocess
import sysconfig


class CUDAExtension(Pybind11Extension):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


class CUDA_build_ext(build_ext):
    def build_extension(self, ext):
        cuda_sources = [source for source in ext.sources if source.endswith(".cu")]
        if not cuda_sources:
            return super().build_extension(ext)

        output_dir = os.path.abspath(self.build_lib)
        os.makedirs(output_dir, exist_ok=True)

        nvcc_path = shutil.which("nvcc")
        if not nvcc_path:
            raise RuntimeError("nvcc not found. Please ensure CUDA is installed and nvcc is in PATH.")

        python_include = sysconfig.get_path("include")
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        output_path = os.path.join(output_dir, ext.name + ext_suffix)

        cmd = [
            nvcc_path,
            "-shared",
            "-Xcompiler", "-fPIC",
            "-Xcompiler", "-O3",
            "-O3",
            "-arch=sm_86",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "-std=c++17",
            "-I", pybind11.get_include(),
            "-I", python_include,
            "-I", "/usr/local/cuda/include",
            "-L", "/usr/local/cuda/lib64",
            "-lcudart",
            "-o", output_path,
            *cuda_sources,
        ]

        print("Compiling CUDA extension with nvcc...")
        print("Command:", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)
            raise RuntimeError("nvcc compilation failed")

        print(f"Successfully compiled {output_path}")


ext_modules = [
    CUDAExtension(
        "hgemm",
        ["hgemm_pybind.cu"],
    ),
]


from setuptools import setup


setup(
    name="hgemm",
    ext_modules=ext_modules,
    cmdclass={"build_ext": CUDA_build_ext},
    zip_safe=False,
    python_requires=">=3.8",
)
