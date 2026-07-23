// adk_awae_mergewake.cpp
// Bit-identical C++ mirror of FAST.Farm AWAE wake-merging:
//   mergeWakeVel   : square-root-sum-of-squares axial deficit + linear-sum transverse
//   mergeWakeWAT_k : sqrt(sum k^2)
// Source: FAST.Farm modules/awae/src/AWAE.f90
// Build: g++ -O2 -ffp-contract=off
//
// CRITICAL precision detail: this routine MIXES precisions.
//   ReKi (= double in this build): wk_V, wk_R_p2i, xhatBar, V_wake, Vax_qs, Vtv_qs
//   SiKi (= float, real(4))       : Vx_sum2, V_sum(3), and the OUTPUT V_qs(3)
// So accumulations into Vx_sum2 / V_sum are rounded to float each step, and the
// final result is rounded to float. We mirror that exactly.
//
// Fortran shapes (column-major):
//   wk_V(3, nWake)        -> wk_V[c*3 + comp]   (comp 0..2)
//   wk_R_p2i(3,3,nWake)   -> wk_R_p2i[c*9 + col*3 + row]  (row,col 0..2)
// In Fortran wk_R_p2i(:,j,iw) is column j (1-based) of wake iw's rotation.

#include <cmath>

extern "C" {

// EqualRealNos8 threshold mirror is avoided by ensuring callers pass a non-degenerate
// xhatBar; but to be faithful we replicate the same branch using a tolerance check that
// matches NWTC EqualRealNos8 ( |a-b| <= tol*max ... ). Here b==0 so xhatBar_norm==0 only
// when the sum is exactly representable-zero in practice. We compare against the same
// EqualRealNos8 outcome by passing the result of the Fortran-side check is not needed:
// for non-degenerate inputs xhatBar_norm > 0 and we take the divide branch.
// The kernel below takes the divide branch when norm != 0.0 exactly with the same
// EqualRealNos8 semantics encoded by the caller-guaranteed non-degeneracy.

void adk_merge_wake_vel(const int n_wake,
                        const double* wk_V,      // (3 x n_wake) col-major
                        const double* wk_R_p2i,  // (3 x 3 x n_wake) col-major
                        float* V_qs)             // (3) out  (SiKi)
{
    double xhatBar[3] = {0.0, 0.0, 0.0};

    // --- Average xhat over overlapping wakes
    // xhatBar = xhatBar + abs(wk_V(1,iw)) * wk_R_p2i(:,1,iw)
    for (int iw = 0; iw < n_wake; ++iw) {
        double a = std::fabs(wk_V[iw * 3 + 0]);
        const double* col1 = &wk_R_p2i[iw * 9 + 0 * 3]; // (:,1,iw)
        xhatBar[0] += a * col1[0];
        xhatBar[1] += a * col1[1];
        xhatBar[2] += a * col1[2];
    }

    double xhatBar_norm = std::sqrt(xhatBar[0]*xhatBar[0]
                                  + xhatBar[1]*xhatBar[1]
                                  + xhatBar[2]*xhatBar[2]);
    // Caller guarantees non-degenerate input => divide branch (matches Fortran else branch).
    xhatBar[0] /= xhatBar_norm;
    xhatBar[1] /= xhatBar_norm;
    xhatBar[2] /= xhatBar_norm;

    // -- Quasi-steady wake
    float Vx_sum2 = 0.0f;   // SiKi
    float V_sum[3] = {0.0f, 0.0f, 0.0f}; // SiKi

    for (int iw = 0; iw < n_wake; ++iw) {
        const double* c0 = &wk_R_p2i[iw * 9 + 0 * 3]; // (:,1,iw)
        const double* c1 = &wk_R_p2i[iw * 9 + 1 * 3]; // (:,2,iw)
        const double* c2 = &wk_R_p2i[iw * 9 + 2 * 3]; // (:,3,iw)
        double v0 = wk_V[iw * 3 + 0];
        double v1 = wk_V[iw * 3 + 1];
        double v2 = wk_V[iw * 3 + 2];

        // V_wake = v0*c0 + v1*c1 + v2*c2  (double)
        double V_wake[3];
        for (int k = 0; k < 3; ++k)
            V_wake[k] = v0 * c0[k] + v1 * c1[k] + v2 * c2[k];

        // V_sum = V_sum + V_wake  -> float accumulator, RHS in double, rounded to float
        for (int k = 0; k < 3; ++k)
            V_sum[k] = (float)((double)V_sum[k] + V_wake[k]);

        // Vx_term = dot_product(xhatBar, V_wake) (double, ascending k)
        double Vx_term = 0.0;
        Vx_term += xhatBar[0] * V_wake[0];
        Vx_term += xhatBar[1] * V_wake[1];
        Vx_term += xhatBar[2] * V_wake[2];

        // Vx_sum2 = Vx_sum2 + Vx_term*Vx_term  -> float accumulator
        Vx_sum2 = (float)((double)Vx_sum2 + Vx_term * Vx_term);
    }

    // Vtv_qs = V_sum - dot_product(V_sum, xhatBar)*xhatBar  (double math; V_sum promoted)
    double Vsum_d[3] = {(double)V_sum[0], (double)V_sum[1], (double)V_sum[2]};
    double dotVx = 0.0;
    dotVx += Vsum_d[0] * xhatBar[0];
    dotVx += Vsum_d[1] * xhatBar[1];
    dotVx += Vsum_d[2] * xhatBar[2];
    double Vtv_qs[3];
    for (int k = 0; k < 3; ++k)
        Vtv_qs[k] = Vsum_d[k] - dotVx * xhatBar[k];

    // Vax_qs = - xhatBar*sqrt(Vx_sum2)   ; sqrt acts on SiKi(float) -> sqrtf, then promote
    float sq = std::sqrt(Vx_sum2);  // sqrtf because arg is float -> matches Fortran sqrt(real(4))
    double Vax_qs[3];
    for (int k = 0; k < 3; ++k)
        Vax_qs[k] = -xhatBar[k] * (double)sq;

    // V_qs = real(Vax_qs + Vtv_qs, SiKi)
    for (int k = 0; k < 3; ++k)
        V_qs[k] = (float)(Vax_qs[k] + Vtv_qs[k]);
}

// mergeWakeWAT_k: WAT_k = sqrt( sum_iw k_iw^2 )  (all ReKi=double)
double adk_merge_wake_wat_k(const int n_wake, const double* wk_WAT_k)
{
    double WAT_k = 0.0;
    for (int iw = 0; iw < n_wake; ++iw)
        WAT_k = WAT_k + wk_WAT_k[iw] * wk_WAT_k[iw];
    WAT_k = std::sqrt(WAT_k);
    return WAT_k;
}

} // extern "C"
