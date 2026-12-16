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

// Bottom callback: at time t fill beta_hat (bottom deviation) and
// gamma_hat (d beta / dt) as Fourier coefficients.
using DNOBottomFunc = std::function<void(
    double t,
    DNOVec& beta_hat,
    DNOVec& gamma_hat)>;

// Time integration method.
enum class TimeIntegrationMethod {
    RK45Adaptive, // Dormand-Prince RK45(5(4)) with adaptive step size
    RK4Fixed      // classical RK4 with a nominally fixed step size
};

// Shared runtime configuration and output settings.
// The application initializes this instance before running the solver.
struct DNOConfig {
    double h0 = 0.0;          // mean depth
    double g = 9.81;          // gravity
    int M = 0;                // max power of eta (free-surface order)
    int Mb = 0;               // max power of beta (bottom order)
    bool dealias = true;      // use dealiased products when true

    double t0 = 0.0;          // integration start time
    double t_end = 0.0;       // integration end time
    double Ta = -1.0;          // nolinear relaxation time for adjustment initialization scheme(closed if <= 0)
    double adj_order = 2.0;   // nolinear relaxation expo for adjustment initialization scheme(unused if Ta <= 0)
    std::vector<double> x_axis; // physical grid
    std::vector<double> k_axis; // angular wavenumber axis (rad/m)
    double k_max = 0.0;       // max |k|, used by the low-pass filter
    DNOBottomFunc bc_func;    // beta/gamma callback

    // Time integration settings
    double dt_init = 1e-4;    // initial step (RK45) or nominal fixed step (RK4)
    double filter_dt = 0.0;   // low-pass filter interval; <= 0 disables filtering
    double rtol = 1e-8;       // relative tolerance for RK45
    double atol = 1e-10;      // absolute tolerance for RK45
    size_t max_steps = 100000; // maximum number of accepted/completed steps
    TimeIntegrationMethod method = TimeIntegrationMethod::RK45Adaptive;

    // Output settings
    bool out_on = false;               // enable output recording
    double out_dt = 0.0;               // output interval; must be > 0 when out_on is true
    std::string eta_file = "eta.txt";
    std::string xi_file = "xi.txt";
    std::string beta_file = "beta.txt";
    std::string evi_file = "EVI.txt";
};

extern DNOConfig g_cfg;

// All reusable vectors are kept in this single global instance.
// Not thread-safe: run one DNO calculation per process/thread.
struct DNOBuf {
    // Power tables and spectral operator factors
    std::vector<double> fact;             // [0!, 1!, ...]
    std::vector<DNOVec> eta_pow;          // eta^p, p = 0, 1, ...
    std::vector<DNOVec> beta_pow;         // beta^p, p = 0, 1, ...
    std::vector<DNOVec> k_pow;            // k^p = D^p, p = 0, 1, ...
    DNOVec k_tanh;                        // tanh(h0 * k)
    DNOVec k_sech;                        // sech(h0 * k)

    // Dirichlet-Neumann operator workspaces, indexed by m0 * (M + 1) + m1
    std::vector<DNOVec> G1_rows;
    std::vector<DNOVec> G2_rows;
    DNOVec G1;                            // sum of G1_rows
    DNOVec G2;                            // sum of G2_rows
    DNOVec term;                          // reusable recurrence term

    // Fields and scratch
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

    // RK stages shared by RK45 and RK4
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

    // Output integrands
    std::vector<double> f_Ek;
    std::vector<double> f_Ep;
    std::vector<double> f_I;
    std::vector<double> f_V;

    // FSAL cache for RK45: k1 at time k1_t
    double k1_t = 0.0;
    bool k1_ok = false;

    // Resize every workspace for N grid points and the current M/Mb.
    void resize(size_t N);
};

extern DNOBuf g_buf;

// Fourier-space product out = a * b.
// Uses zero-padded dealiasing when g_cfg.dealias is true; out may alias a or b.
void mul_hat(DNOVec& out, const DNOVec& a, const DNOVec& b);
inline void mul_hat(DNOVec& a, const DNOVec& b) { mul_hat(a, a, b); }

// Resize the global workspaces and rebuild k/eta/beta power tables from
// eta_hat, beta_hat and g_cfg. Must be called before the partial_* functions.
void init_DNO_workspace_2d(const DNOVec& eta_hat, const DNOVec& beta_hat);

// d eta / dt = G(beta, eta)[xi, gamma]
void partial_eta_partial_t_2d(
    double t,
    const DNOVec& xi_hat,
    const DNOVec& gamma_hat,
    DNOVec& eta_t_hat);

// d xi / dt = -g*eta - 0.5*(xi_x^2 - G^2 - 2*eta_x*xi_x*G)/(1 + eta_x^2)
// G_hat is the d eta/dt returned by partial_eta_partial_t_2d.
void partial_xi_partial_t_2d(
    double t,
    const DNOVec& xi_hat,
    const DNOVec& G_hat,
    DNOVec& xi_t_hat);

#endif // DNO_CALC_OE_H
