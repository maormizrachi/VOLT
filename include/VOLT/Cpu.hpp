/*! \file Cpu.hpp
  \brief Host CPU state that code compiled for the x86-64 baseline (SSE) needs clean
*/
#ifndef VOLT_CPU_HPP
#define VOLT_CPU_HPP

namespace VOLT
{
/*! \brief Clears the upper halves of the AVX registers (vzeroupper) on x86-64 CPUs that have AVX; elsewhere it does
    nothing. A library that uses them without clearing them afterwards (Open MPI's AVX reductions, for one) leaves the
    thread paying a penalty on every later SSE or 128-bit math instruction, several times slower: call it after such
    calls and before math-heavy loops. It costs about a cycle. */
inline void ClearUpperAvxState()
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool hasAvx = __builtin_cpu_supports("avx");
    if(hasAvx)
        asm volatile("vzeroupper" ::: "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9",
                     "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
#endif
}
} // namespace VOLT

#endif // VOLT_CPU_HPP
