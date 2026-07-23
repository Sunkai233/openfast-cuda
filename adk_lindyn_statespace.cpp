// adk_lindyn_statespace.cpp
// Bit-identical C++ mirror of LinDyn continuous-state derivative:
//   dxdt%q = matmul(p%AA, x%q) + matmul(p%BB, u%Fext)   then zero inactive DOFs
// Source: openfast/modules/lindyn/src/LinDyn.f90  (LD_CalcContStateDeriv)
// Build: g++ -O2 -ffp-contract=off
// ReKi = double in this build.
//
// Shapes:  AA(nq,nq), x%q(nq);  BB(nq,nx), Fext(nx);  dxdt%q(nq).  nq = 2*nx.
// Fortran arrays are column-major: AA(i,j) at C index (j*nq + i), BB(i,j) at (j*nq + i).
// matmul(A,x)[i] = sum_k A(i,k)*x(k), accumulated k=1..n (ascending) to mirror
// gfortran's built-in matmul (no external BLAS).

#include <cstdint>

extern "C" {

// activeDOFs is length nx (1 = active, 0 = inactive), matching p%activeDOFs(1:nx).
void adk_lindyn_dxdt(const double* AA,        // [nq*nq] col-major
                     const double* xq,        // [nq]
                     const double* BB,        // [nq*nx] col-major
                     const double* Fext,      // [nx]
                     const int nx,
                     const int* activeDOFs,    // [nx]
                     double* dxdt)            // [nq] out
{
    const int nq = 2 * nx;

    // matmul(AA, xq): for each row i, sum over k=0..nq-1
    for (int i = 0; i < nq; ++i) {
        double accA = 0.0;
        for (int k = 0; k < nq; ++k) {
            accA += AA[(long)k * nq + i] * xq[k];
        }
        double accB = 0.0;
        for (int k = 0; k < nx; ++k) {
            accB += BB[(long)k * nq + i] * Fext[k];
        }
        dxdt[i] = accA + accB;
    }

    // --- Deactivating Constant DOFs
    // do iDOF = 1,nx: if (.not. activeDOFs(iDOF)) { dxdt(iDOF)=0; dxdt(iDOF+nx)=0 }
    for (int iDOF = 0; iDOF < nx; ++iDOF) {
        if (!activeDOFs[iDOF]) {
            dxdt[iDOF]      = 0.0;
            dxdt[iDOF + nx] = 0.0;
        }
    }
}

} // extern "C"
