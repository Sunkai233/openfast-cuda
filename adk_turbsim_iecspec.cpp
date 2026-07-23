// adk_turbsim_iecspec.cpp
// Bit-identical C++ mirror of TurbSim velocity spectra:
//   Spec_IECKAI  (IEC 61400-1 Kaimal PSD)
//   Spec_IECVKM  (IEC 61400-1 von Karman PSD)
// Source: openfast/modules/turbsim/src/VelocitySpectra.f90
// Build flags must mirror real OpenFAST: g++ -O2 -ffp-contract=off
// All reals are double in this build (-fdefault-real-8 on the Fortran side; ReKi=double).
//
// Fortran array Spec(NumFreq,3) is column-major => Spec(I,IVec) at C index (IVec*NumFreq + I).

#include <cmath>

extern "C" {

// Spec_IECKAI ( UHub, SigmaIEC(3), L_K(3), Freq(NumFreq), NumFreq, Spec(NumFreq,3) )
void adk_spec_ieckai(const double UHub,
                     const double* SigmaIEC,   // [3]
                     const double* L_k,        // [3]
                     const double* Freq,       // [NumFreq]
                     const int NumFreq,
                     double* Spec)             // [NumFreq*3] column-major
{
    // REAL(ReKi),PARAMETER :: Exp1 = 5.0/3.0   (double division)
    const double Exp1 = 5.0 / 3.0;

    double L_over_U[3];
    double SigmaLU[3];

    // L_over_U = L_k / UHub
    // SigmaLU  = 4.0 * SigmaIEC**2 * L_over_U    (array op)
    // SigmaIEC**2 -> repeated multiply
    for (int j = 0; j < 3; ++j) {
        L_over_U[j] = L_k[j] / UHub;
        SigmaLU[j]  = 4.0 * (SigmaIEC[j] * SigmaIEC[j]) * L_over_U[j];
    }

    for (int IVec = 0; IVec < 3; ++IVec) {
        L_over_U[IVec] = 6.0 * L_over_U[IVec];
        for (int I = 0; I < NumFreq; ++I) {
            // Spec(I,IVec) = SigmaLU(IVec) / ( 1.0 + L_over_U(IVec)*Freq(I) )**Exp1
            double base = 1.0 + L_over_U[IVec] * Freq[I];
            Spec[IVec * NumFreq + I] = SigmaLU[IVec] / std::pow(base, Exp1);
        }
    }
}

// Spec_IECVKM ( UHub, SigmaIEC_u, IntegralScale(3), Freq(NumFreq), NumFreq, Spec(NumFreq,3) )
void adk_spec_iecvkm(const double UHub,
                     const double SigmaIEC_u,
                     const double* IntegralScale, // [3], only (1) used
                     const double* Freq,          // [NumFreq]
                     const int NumFreq,
                     double* Spec)                // [NumFreq*3] column-major
{
    const double Exp1 = 5.0 / 6.0;
    const double Exp2 = 11.0 / 6.0;

    // L1_U   = IntegralScale(1)/UHub
    // SigmaL1_U = 2.0*SigmaIEC_u*SigmaIEC_u*L1_U
    double L1_U      = IntegralScale[0] / UHub;
    double SigmaL1_U = 2.0 * SigmaIEC_u * SigmaIEC_u * L1_U;

    for (int I = 0; I < NumFreq; ++I) {
        // FLU2 = ( Freq(I)*L1_U )**2   -> repeated multiply
        double t  = Freq[I] * L1_U;
        double FLU2 = t * t;
        double Tmp  = 1.0 + 71.0 * FLU2;

        // Spec(I,1) = 2.0*SigmaL1_U/Tmp**Exp1
        Spec[0 * NumFreq + I] = 2.0 * SigmaL1_U / std::pow(Tmp, Exp1);
        // Spec(I,2) = SigmaL1_U*( 1.0 + 189.0*FLU2 )/Tmp**Exp2
        Spec[1 * NumFreq + I] = SigmaL1_U * (1.0 + 189.0 * FLU2) / std::pow(Tmp, Exp2);
        // Spec(I,3) = Spec(I,2)
        Spec[2 * NumFreq + I] = Spec[1 * NumFreq + I];
    }
}

} // extern "C"
