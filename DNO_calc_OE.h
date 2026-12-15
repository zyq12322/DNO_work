#ifndef DNO_CALC_OE_H
#define DNO_CALC_OE_H

#include "var_op_function.h"
#include "dealiaser.h"

#include <vector>
#include <complex>
#include <functional>
#include <string>
#include <cstddef>

using DNOComp = std::complex<double>;
using DNOVec = std::vector<DNOComp>;

// beta/gamma callback
using DNOBottomFunc = std::function<void(
    double t,
    DNOVec& beta_hat,
    DNOVec& gamma_hat)>;

// Shared DNO configuration. All libraries read this instance.
struct DNOConfig {
    double h0 = 0.0;          // mean depth
    double g = 9.81;          // gravity
    int M = 0;                // max power of eta
    int Mb = 0;               // max power of beta
    bool dealias = true;      // use dealiaser for nonlinear products

    double t0 = 0.0;
    double t_end = 0.0;
    std::vector<double> x_axis;
    std::vector<double> k_axis;
    double k_max = 0.0;
    DNOBottomFunc bc_func;

    // output settings
    bool out_on = false;
    double out_dt = 0.0;
    std::string eta_file = "eta.txt";
    std::string xi_file = "xi.txt";
    std::string beta_file = "beta.txt";
    std::string evi_file = "EVI.txt";
};

extern DNOConfig g_cfg;

// All reusable vectors live in this single global instance.
// Not thread-safe: run one DNO calculation per process/thread.
struct DNOBuf {
    // eta, beta and k powers
    std::vector<double> fact;
    std::vector<DNOVec> eta_pow;
    std::vector<DNOVec> beta_pow;
    std::vector<DNOVec> k_pow;
    DNOVec k_tanh;
    DNOVec k_sech;

    // Dirichlet-Neumann operator workspaces
    std::vector<DNOVec> G1_rows;
    std::vector<DNOVec> G2_rows;
    DNOVec G1;
    DNOVec G2;
    DNOVec term;

    // fields and scratch
    DNOVec beta_hat;
    DNOVec gamma_hat;
    DNOVec eta_phy;
    DNOVec xi_phy;
    DNOVec beta_phy;
    DNOVec eta_x_hat;
    DNOVec xi_x_hat;
    DNOVec tmp1;
    DNOVec tmp2;
    DNOVec mul1;
    DNOVec mul2;
    DNOVec etax_xi;
    DNOVec G_hat;

    // RK stages: RK45 and RK4 share them
    DNOVec k1e, k1x;
    DNOVec k2e, k2x;
    DNOVec k3e, k3x;
    DNOVec k4e, k4x;
    DNOVec k5e, k5x;
    DNOVec k6e, k6x;
    DNOVec k7e, k7x;
    DNOVec eta_tmp;
    DNOVec xi_tmp;
    DNOVec eta_err;
    DNOVec xi_err;

    // output integrands
    std::vector<double> f_Ek;
    std::vector<double> f_Ep;
    std::vector<double> f_I;
    std::vector<double> f_V;

    // FSAL cache for RK45
    double k1_t = 0.0;
    bool k1_ok = false;

    void resize(size_t N);
};

extern DNOBuf g_buf;

// Nonlinear product in Fourier space (dealiased when g_cfg.dealias is true).
void mul_hat(DNOVec& out, const DNOVec& a, const DNOVec& b);
inline void mul_hat(DNOVec& a, const DNOVec& b) { mul_hat(a, a, b); }

// Rebuild k powers and eta/beta powers from the current state and g_cfg.
void init_DNO_workspace_2d(const DNOVec& eta_hat, const DNOVec& beta_hat);

// d eta / dt = G(beta, eta)[xi, gamma]
void partial_eta_partial_t_2d(
    const DNOVec& xi_hat,
    const DNOVec& gamma_hat,
    DNOVec& eta_t_hat);

// d xi / dt = -g*eta - 0.5*(xi_x^2 - G^2 - 2*eta_x*xi_x*G)/(1 + eta_x^2)
void partial_xi_partial_t_2d(
    const DNOVec& xi_hat,
    const DNOVec& G_hat,
    DNOVec& xi_t_hat);

#endif // DNO_CALC_OE_H
