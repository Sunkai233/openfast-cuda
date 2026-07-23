// adk_feam_elemmat.cpp
// Bit-identical C++ mirror of FEAMooring element shape-function integration:
//   6-point Gauss quadrature pre-integration of the beam element mass/stiffness
//   kernels SBEND, STEN, RMASS, RADDM, PMPN, AM, PM, PPA, using cubic Hermite
//   shape functions (SHAP) and quadratic shape functions (PS).
// Source: openfast/modules/feamooring/src/FEAM.f90  (SetPrimaryParameters, Gauss section)
// Build: g++ -O2 -ffp-contract=off  ; ReKi = double.
//
// All literals like 1. 2. 3. 6. 12. 0.5 are double under -fdefault-real-8.
// Integer powers S*S, S*SS done by repeated multiply to mirror gfortran inlining.
// Output arrays are column-major to match Fortran, but since the test compares
// element-by-element with the same index loops, we expose them as flat C arrays
// indexed exactly as written below (the test mirrors these indices).

#include <cmath>

extern "C" {

// NGAUSS = 6 fixed.  All outputs are zero-initialised then accumulated.
// Index conventions (1-based math mapped to 0-based C; we keep explicit dims):
//   AM[4], PM[3]
//   SBEND[4][4], STEN[3][4][4], RMASS[4][4]
//   RADDM[4][4][4][4], PMPN[3][3], PPA[3][3][4]
void adk_feam_elemmat(double* AM,      // [4]
                      double* PM,      // [3]
                      double* SBEND,   // [4*4]    SBEND[I*4+L]
                      double* STEN,    // [3*4*4]  STEN[(m*4+I)*4+L], m=0..2
                      double* RMASS,   // [4*4]    RMASS[I*4+L]
                      double* RADDM,   // [4*4*4*4] RADDM[((I*4+L)*4+M)*4+K]
                      double* PMPN,    // [3*3]    PMPN[I*3+L]
                      double* PPA)     // [3*3*4]  PPA[(I*3+L)*4+K]
{
    const int NGAUSS = 6;
    double GPS[6];
    double GAUSSW[6];

    // 6-point Gaussian quadrature (Abramowitz & Stegun p.916), interval (-1,1)
    GPS[3] = 0.238619186083197;
    GPS[4] = 0.661209386466265;
    GPS[5] = 0.932469514203152;
    GAUSSW[3] = 0.467913934572691;
    GAUSSW[4] = 0.360761573048139;
    GAUSSW[5] = 0.171324492379170;
    GPS[0] = -GPS[5];
    GPS[1] = -GPS[4];
    GPS[2] = -GPS[3];
    GAUSSW[0] = GAUSSW[5];
    GAUSSW[1] = GAUSSW[4];
    GAUSSW[2] = GAUSSW[3];

    // change integration interval from (-1,1) to (0,1)
    for (int I = 0; I < NGAUSS; ++I) {
        GPS[I]    = (GPS[I] + 1.) / 2.;
        GAUSSW[I] = GAUSSW[I] / 2.;
    }

    // Shape functions at gauss points
    double SHAP[6][4], SHAPS[6][4], SHAPSS[6][4], PS[6][3];
    for (int N = 0; N < NGAUSS; ++N) {
        double S   = GPS[N];
        double SS  = S * S;
        double SSS = S * SS;

        SHAP[N][0]   = 1. - 3.*SS + 2.*SSS;
        SHAPS[N][0]  =    - 6.*S  + 6.*SS;
        SHAPSS[N][0] =    - 6.    + 12.*S;

        SHAP[N][1]   = S  - 2.*SS + SSS;
        SHAPS[N][1]  = 1. - 4.*S  + 3.*SS;
        SHAPSS[N][1] =    - 4.    + 6.*S;

        SHAP[N][2]   = 3.*SS - 2.*SSS;
        SHAPS[N][2]  = 6.*S  - 6.*SS;
        SHAPSS[N][2] = 6.    - 12.*S;

        SHAP[N][3]   = -SS   + SSS;
        SHAPS[N][3]  = -2.*S + 3.*SS;
        SHAPSS[N][3] = -2.   + 6.*S;

        PS[N][0] = 1. - 3.*S + 2.*SS;
        PS[N][1] = 4.*S - 4.*SS;
        PS[N][2] = 2.*SS - S;
    }

    // Zero outputs
    for (int I = 0; I < 4; ++I) {
        AM[I] = 0.;
        for (int L = 0; L < 4; ++L) {
            SBEND[I*4+L] = 0.;
            STEN[(0*4+I)*4+L] = 0.;
            STEN[(1*4+I)*4+L] = 0.;
            STEN[(2*4+I)*4+L] = 0.;
            RMASS[I*4+L] = 0.;
            for (int M = 0; M < 4; ++M)
                for (int K = 0; K < 4; ++K)
                    RADDM[((I*4+L)*4+M)*4+K] = 0.;
        }
    }
    for (int I = 0; I < 3; ++I) {
        PM[I] = 0.;
        for (int L = 0; L < 3; ++L) {
            PMPN[I*3+L] = 0.;
            for (int K = 0; K < 4; ++K)
                PPA[(I*3+L)*4+K] = 0.;
        }
    }

    // Integrate by Gaussian quadrature
    for (int N = 0; N < NGAUSS; ++N) {
        double W = GAUSSW[N];

        for (int I = 0; I < 4; ++I) {
            AM[I] = AM[I] + SHAP[N][I] * W;

            for (int L = 0; L < 4; ++L) {
                SBEND[I*4+L]      = SBEND[I*4+L] + SHAPSS[N][I]*SHAPSS[N][L]*W;
                STEN[(0*4+I)*4+L] = STEN[(0*4+I)*4+L] + PS[N][0]*SHAPS[N][I]*SHAPS[N][L]*W;
                STEN[(1*4+I)*4+L] = STEN[(1*4+I)*4+L] + PS[N][1]*SHAPS[N][I]*SHAPS[N][L]*W;
                STEN[(2*4+I)*4+L] = STEN[(2*4+I)*4+L] + PS[N][2]*SHAPS[N][I]*SHAPS[N][L]*W;
                RMASS[I*4+L]      = RMASS[I*4+L] + SHAP[N][I]*SHAP[N][L]*W;

                for (int M = 0; M < 4; ++M)
                    for (int K = 0; K < 4; ++K)
                        RADDM[((I*4+L)*4+M)*4+K] =
                            RADDM[((I*4+L)*4+M)*4+K] + SHAPS[N][I]*SHAPS[N][L]*SHAP[N][M]*SHAP[N][K]*W;
            }
        }

        for (int I = 0; I < 3; ++I) {
            PM[I] = PM[I] + PS[N][I]*W;
            for (int L = 0; L < 3; ++L) {
                PMPN[I*3+L] = PMPN[I*3+L] + PS[N][I]*PS[N][L]*W;
                for (int K = 0; K < 4; ++K)
                    PPA[(I*3+L)*4+K] = PPA[(I*3+L)*4+K] + PS[N][I]*PS[N][L]*SHAP[N][K]*W;
            }
        }
    }
}

} // extern "C"
