# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

from .builder import CPUOpBuilder

from ..builder import _cpu_info


class ReflowCPUOp(CPUOpBuilder):
    """The kernels are host kernels, so the host CPU decides whether they can run."""

    def _cpu_flags(self):
        _, flags = _cpu_info()
        return flags

    def simd_width(self):
        width = super().simd_width()
        if width == '-D__AVX512__':
            flags = self._cpu_flags()
            required = {'avx512f', 'avx512bw', 'avx512dq', 'avx512vl'}
            if not required.issubset(flags):
                return '-D__AVX256__' if {'avx2', 'fma', 'f16c'}.issubset(flags) else '-D__SCALAR__'
        return width

    def cxx_args(self):
        args = super().cxx_args()
        if self.simd_width() == '-D__SVE__':
            # A compiler targeting an older ISA may omit __ARM_FEATURE_SVE with -march=native.
            # Keep the AArch64 NEON implementation available for that build.
            args.append('-D__NEON__')
        return args

    def is_compatible(self, verbose=False):
        simd_width = self.simd_width()
        if simd_width in ('-D__NEON__', '-D__SVE__'):
            return super().is_compatible(verbose)
        if simd_width not in ('-D__AVX256__', '-D__AVX512__'):
            if verbose:
                self.warning(f'{self.name} requires AVX2, AVX-512 or AArch64 NEON')
            return False
        flags = self._cpu_flags()
        required_flags = {'avx2', 'fma', 'f16c'}
        if simd_width == '-D__AVX512__':
            required_flags.update(('avx512f', 'avx512bw', 'avx512dq', 'avx512vl'))
        if not required_flags.issubset(flags):
            if verbose:
                self.warning(f'{self.name} requires CPU flags {sorted(required_flags)}')
            return False
        return super().is_compatible(verbose)

    def include_paths(self):
        return ['csrc/includes']
