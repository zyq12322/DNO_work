#include "DNO_time_integral.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

// Evaluate d eta / dt and d xi / dt at time t.
// The bottom callback supplies beta(t) and gamma(t) = d beta / dt in Fourier
// space; the workspace is refreshed before evaluating the DNO operator.
void dno_rhs(
    double t,
    const DNOVec& eta,
    const DNOVec& xi,
    DNOVec& deta,
    DNOVec& dxi)
{
    const size_t N = eta.size();
    if (N == 0 || xi.size() != N) {
        throw std::invalid_argument("dno_rhs: state size mismatch or empty");
    }
    if (!g_cfg.bc_func) {
        throw std::invalid_argument("dno_rhs: bc_func not set");
    }

    g_buf.resize(N);
    std::fill(g_buf.beta_hat.begin(), g_buf.beta_hat.end(), DNOComp(0.0, 0.0));
    std::fill(g_buf.gamma_hat.begin(), g_buf.gamma_hat.end(), DNOComp(0.0, 0.0));
    g_cfg.bc_func(t, g_buf.beta_hat, g_buf.gamma_hat);

    init_DNO_workspace_2d(eta, g_buf.beta_hat);
    partial_eta_partial_t_2d(xi, g_buf.gamma_hat, deta);
    partial_xi_partial_t_2d(xi, deta, dxi);
}

// Apply the low-pass transfer function H to eta and xi spectra.
void apply_lp(DNOState& state, const std::vector<double>& H)
{
    for (size_t i = 0; i < state.eta_hat.size(); ++i) {
        state.eta_hat[i] *= H[i];
        state.xi_hat[i] *= H[i];
    }
}

// Write an output record if the recorder is enabled and due at time t.
void record_due(double t, const DNOState& state)
{
    if (recorder && recorder->due(t)) {
        recorder->record(t, state.eta_hat, state.xi_hat);
    }
}

} // namespace

RK45AttemptResult rk45_step(
    double t, double dt,
    DNOState& state,
    double rtol, double atol,
    double safety, double min_factor, double max_factor)
{
    const size_t N = state.eta_hat.size();
    auto& b = g_buf;

    // Dormand-Prince RK45(5(4)) Butcher tableau.
    constexpr double c2 = 1.0 / 5.0, c3 = 3.0 / 10.0, c4 = 4.0 / 5.0;
    constexpr double c5 = 8.0 / 9.0, c6 = 1.0, c7 = 1.0;
    constexpr double a21 = 1.0 / 5.0;
    constexpr double a31 = 3.0 / 40.0, a32 = 9.0 / 40.0;
    constexpr double a41 = 44.0 / 45.0, a42 = -56.0 / 15.0, a43 = 32.0 / 9.0;
    constexpr double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0,
                     a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    constexpr double a61 = 9017.0 / 3168.0, a62 = -355.0 / 33.0,
                     a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0,
                     a65 = -5103.0 / 18656.0;
    constexpr double a71 = 35.0 / 384.0, a73 = 500.0 / 1113.0,
                     a74 = 125.0 / 192.0, a75 = -2187.0 / 6784.0,
                     a76 = 11.0 / 84.0;
    constexpr double b1 = a71, b3 = a73, b4 = a74, b5 = a75, b6 = a76;
    constexpr double b1s = 5179.0 / 57600.0,
                     b3s = 7571.0 / 16695.0,
                     b4s = 393.0 / 640.0,
                     b5s = -92097.0 / 339200.0,
                     b6s = 187.0 / 2100.0,
                     b7s = 1.0 / 40.0;

    // FSAL: k7 from the last accepted step is at the new state and time,
    // so it can be reused as k1 for the next step.
    const bool reuse = b.k1_ok && std::abs(b.k1_t - t) < 1e-15;
    if (!reuse) {
        dno_rhs(t, state.eta_hat, state.xi_hat, b.k1e, b.k1x);
        b.k1_t = t;
        b.k1_ok = true;
    }

    for (size_t i = 0; i < N; ++i) {
        b.eta_tmp[i] = state.eta_hat[i] + dt * a21 * b.k1e[i];
        b.xi_tmp[i] = state.xi_hat[i] + dt * a21 * b.k1x[i];
    }
    dno_rhs(t + c2 * dt, b.eta_tmp, b.xi_tmp, b.k2e, b.k2x);

    for (size_t i = 0; i < N; ++i) {
        b.eta_tmp[i] = state.eta_hat[i] + dt * (a31 * b.k1e[i] + a32 * b.k2e[i]);
        b.xi_tmp[i] = state.xi_hat[i] + dt * (a31 * b.k1x[i] + a32 * b.k2x[i]);
    }
    dno_rhs(t + c3 * dt, b.eta_tmp, b.xi_tmp, b.k3e, b.k3x);

    for (size_t i = 0; i < N; ++i) {
        b.eta_tmp[i] = state.eta_hat[i]
                     + dt * (a41 * b.k1e[i] + a42 * b.k2e[i] + a43 * b.k3e[i]);
        b.xi_tmp[i] = state.xi_hat[i]
                    + dt * (a41 * b.k1x[i] + a42 * b.k2x[i] + a43 * b.k3x[i]);
    }
    dno_rhs(t + c4 * dt, b.eta_tmp, b.xi_tmp, b.k4e, b.k4x);

    for (size_t i = 0; i < N; ++i) {
        b.eta_tmp[i] = state.eta_hat[i]
                     + dt * (a51 * b.k1e[i] + a52 * b.k2e[i]
                           + a53 * b.k3e[i] + a54 * b.k4e[i]);
        b.xi_tmp[i] = state.xi_hat[i]
                    + dt * (a51 * b.k1x[i] + a52 * b.k2x[i]
                          + a53 * b.k3x[i] + a54 * b.k4x[i]);
    }
    dno_rhs(t + c5 * dt, b.eta_tmp, b.xi_tmp, b.k5e, b.k5x);

    for (size_t i = 0; i < N; ++i) {
        b.eta_tmp[i] = state.eta_hat[i]
                     + dt * (a61 * b.k1e[i] + a62 * b.k2e[i] + a63 * b.k3e[i]
                           + a64 * b.k4e[i] + a65 * b.k5e[i]);
        b.xi_tmp[i] = state.xi_hat[i]
                    + dt * (a61 * b.k1x[i] + a62 * b.k2x[i] + a63 * b.k3x[i]
                          + a64 * b.k4x[i] + a65 * b.k5x[i]);
    }
    dno_rhs(t + c6 * dt, b.eta_tmp, b.xi_tmp, b.k6e, b.k6x);

    for (size_t i = 0; i < N; ++i) {
        b.eta_tmp[i] = state.eta_hat[i]
                     + dt * (a71 * b.k1e[i] + a73 * b.k3e[i] + a74 * b.k4e[i]
                           + a75 * b.k5e[i] + a76 * b.k6e[i]);
        b.xi_tmp[i] = state.xi_hat[i]
                    + dt * (a71 * b.k1x[i] + a73 * b.k3x[i] + a74 * b.k4x[i]
                          + a75 * b.k5x[i] + a76 * b.k6x[i]);
    }
    dno_rhs(t + c7 * dt, b.eta_tmp, b.xi_tmp, b.k7e, b.k7x);

    // Embedded error estimate: 5th-order solution minus the 4th-order solution.
    for (size_t i = 0; i < N; ++i) {
        b.eta_err[i] = dt * ((b1 - b1s) * b.k1e[i]
                           + (b3 - b3s) * b.k3e[i]
                           + (b4 - b4s) * b.k4e[i]
                           + (b5 - b5s) * b.k5e[i]
                           + (b6 - b6s) * b.k6e[i]
                           - b7s * b.k7e[i]);
        b.xi_err[i] = dt * ((b1 - b1s) * b.k1x[i]
                          + (b3 - b3s) * b.k3x[i]
                          + (b4 - b4s) * b.k4x[i]
                          + (b5 - b5s) * b.k5x[i]
                          + (b6 - b6s) * b.k6x[i]
                          - b7s * b.k7x[i]);
    }

    // Weighted RMS error norm over eta and xi coefficients.
    double sum_sq = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const double se = atol + rtol * std::abs(state.eta_hat[i]);
        const double sx = atol + rtol * std::abs(state.xi_hat[i]);
        const double re = std::abs(b.eta_err[i]) / se;
        const double rx = std::abs(b.xi_err[i]) / sx;
        sum_sq += re * re + rx * rx;
    }
    const double err_norm = std::sqrt(sum_sq / (2.0 * static_cast<double>(N)));

    RK45AttemptResult res;
    res.err_norm = err_norm;
    // Accept the step only when the normalized error is at most one.
    if (err_norm <= 1.0) {
        res.accepted = true;
        state.eta_hat = b.eta_tmp;
        state.xi_hat = b.xi_tmp;
        std::swap(b.k1e, b.k7e);
        std::swap(b.k1x, b.k7x);
        b.k1_t = t + dt;
        b.k1_ok = true;
    } else {
        res.accepted = false;
    }

    // Local error scales as dt^5; the suggested step scales as err^(-1/5).
    constexpr double expo = 1.0 / 5.0;
    double factor = (err_norm > 0.0)
                  ? safety * std::pow(err_norm, -expo)
                  : max_factor;
    factor = std::min(max_factor, std::max(min_factor, factor));
    res.new_dt = dt * factor;
    return res;
}

// Classical RK4 step: k1..k4 are stored in g_buf, and the state is advanced
// once after all four derivatives have been evaluated.
void rk4_step(double t, double dt, DNOState& state)
{
    if (dt <= 0.0) {
        throw std::invalid_argument("rk4_step: dt must be positive");
    }
    const size_t N = state.eta_hat.size();
    if (N == 0 || state.xi_hat.size() != N) {
        throw std::invalid_argument("rk4_step: state size mismatch or empty");
    }

    auto& b = g_buf;
    b.k1_ok = false;

    const double half_dt = 0.5 * dt;

    dno_rhs(t, state.eta_hat, state.xi_hat, b.k1e, b.k1x);

    for (size_t i = 0; i < N; ++i) {
        b.eta_tmp[i] = state.eta_hat[i] + half_dt * b.k1e[i];
        b.xi_tmp[i] = state.xi_hat[i] + half_dt * b.k1x[i];
    }
    dno_rhs(t + half_dt, b.eta_tmp, b.xi_tmp, b.k2e, b.k2x);

    for (size_t i = 0; i < N; ++i) {
        b.eta_tmp[i] = state.eta_hat[i] + half_dt * b.k2e[i];
        b.xi_tmp[i] = state.xi_hat[i] + half_dt * b.k2x[i];
    }
    dno_rhs(t + half_dt, b.eta_tmp, b.xi_tmp, b.k3e, b.k3x);

    for (size_t i = 0; i < N; ++i) {
        b.eta_tmp[i] = state.eta_hat[i] + dt * b.k3e[i];
        b.xi_tmp[i] = state.xi_hat[i] + dt * b.k3x[i];
    }
    dno_rhs(t + dt, b.eta_tmp, b.xi_tmp, b.k4e, b.k4x);

    const double dt6 = dt / 6.0;
    for (size_t i = 0; i < N; ++i) {
        state.eta_hat[i] += dt6 * (b.k1e[i] + 2.0 * b.k2e[i]
                                 + 2.0 * b.k3e[i] + b.k4e[i]);
        state.xi_hat[i] += dt6 * (b.k1x[i] + 2.0 * b.k2x[i]
                                + 2.0 * b.k3x[i] + b.k4x[i]);
    }
}

namespace {

// RK4 fixed-step time loop. The caller writes the initial output record first.
size_t integrate_rk4(DNOState& state, const std::vector<double>& H_lp)
{
    const bool use_filter = g_cfg.filter_dt > 0.0;
    double t = g_cfg.t0;
    size_t n_steps = 0;
    double t_filt = g_cfg.t0 + g_cfg.filter_dt;

    while (t < g_cfg.t_end) {
        // Floating-point accumulation may leave t just below a filter time.
        // Snap to that time and filter instead of taking a zero-size RK4 step.
        const double eps = 1e-12 * std::max(1.0, std::abs(t));
        if (use_filter) {
            const double to_filt = t_filt - t;
            if (to_filt > 0.0 && to_filt <= eps) {
                t = t_filt;
                apply_lp(state, H_lp);
                while (t_filt <= t) t_filt += g_cfg.filter_dt;
                record_due(t, state);
                continue;
            }
        }

        // Fixed nominal step, shortened at the next filter time or at t_end.
        double dt = g_cfg.dt_init;
        if (t + dt > g_cfg.t_end) dt = g_cfg.t_end - t;
        if (use_filter && t + dt > t_filt) dt = t_filt - t;
        if (dt <= 0.0) {
            throw std::runtime_error(
                "dno_time_integrate: non-positive RK4 step");
        }

        rk4_step(t, dt, state);
        t += dt;
        ++n_steps;
        if (n_steps > g_cfg.max_steps) {
            throw std::runtime_error(
                "dno_time_integrate: g_cfg.max_steps exceeded");
        }

        if (use_filter && t >= t_filt) {
            apply_lp(state, H_lp);
            while (t_filt <= t) t_filt += g_cfg.filter_dt;
        }

        record_due(t, state);

        if (n_steps % 100 == 0) {
            std::cout << "step=" << n_steps
                      << "  t=" << std::scientific << std::setprecision(6) << t
                      << "  dt=" << dt
                      << "  method=RK4" << std::endl;
        }
    }
    return n_steps;
}

// RK45 adaptive time loop. The caller writes the initial output record first.
size_t integrate_rk45(DNOState& state, const std::vector<double>& H_lp)
{
    const bool use_filter = g_cfg.filter_dt > 0.0;
    double t = g_cfg.t0;
    double dt = g_cfg.dt_init;
    size_t n_steps = 0;
    double t_filt = g_cfg.t0 + g_cfg.filter_dt;

    // Do not reuse an FSAL derivative left from a previous run.
    g_buf.k1_ok = false;

    while (t < g_cfg.t_end) {
        if (t + dt > g_cfg.t_end) dt = g_cfg.t_end - t;
        if (use_filter && t + dt > t_filt) dt = t_filt - t;

        const RK45AttemptResult res =
            rk45_step(t, dt, state, g_cfg.rtol, g_cfg.atol, 0.85);

        if (res.accepted) {
            t += dt;
            ++n_steps;
            if (n_steps > g_cfg.max_steps) {
                throw std::runtime_error(
                    "dno_time_integrate: g_cfg.max_steps exceeded");
            }

            if (use_filter && t >= t_filt) {
                apply_lp(state, H_lp);
                g_buf.k1_ok = false;
                while (t_filt <= t) t_filt += g_cfg.filter_dt;
            }

            record_due(t, state);
        }

        if (n_steps % 100 == 0 || !res.accepted) {
            std::cout << "step=" << n_steps
                      << "  t=" << std::scientific << std::setprecision(6) << t
                      << "  dt_used=" << dt
                      << "  new_dt=" << res.new_dt
                      << "  err=" << res.err_norm
                      << "  accepted=" << (res.accepted ? "Y" : "N")
                      << std::endl;
        }

        dt = res.new_dt;
        if (dt < 1e-18) {
            throw std::runtime_error(
                "dno_time_integrate: dt underflow, integration stalled");
        }
    }
    return n_steps;
}

} // namespace

size_t dno_time_integrate(DNOState& state)
{
    if (g_cfg.dt_init <= 0.0) {
        throw std::invalid_argument(
            "dno_time_integrate: g_cfg.dt_init must be positive");
    }
    if (g_cfg.t_end <= g_cfg.t0) {
        throw std::invalid_argument(
            "dno_time_integrate: t_end must exceed t0");
    }
    if (state.eta_hat.empty() || state.eta_hat.size() != state.xi_hat.size()) {
        throw std::invalid_argument(
            "dno_time_integrate: state size mismatch or empty");
    }
    if (!g_cfg.bc_func) {
        throw std::invalid_argument(
            "dno_time_integrate: bc_func is not set");
    }

    // A non-positive g_cfg.filter_dt disables filtering.
    // Build the transfer function once for the whole integration.
    std::vector<double> H_lp;
    if (g_cfg.filter_dt > 0.0) {
        H_lp = build_lowpass_transfer(g_cfg.k_axis);
    }

    if (recorder && recorder->enabled()) {
        recorder->record(g_cfg.t0, state.eta_hat, state.xi_hat);
    }

    switch (g_cfg.method) {
    case TimeIntegrationMethod::RK4Fixed:
        return integrate_rk4(state, H_lp);
    case TimeIntegrationMethod::RK45Adaptive:
        return integrate_rk45(state, H_lp);
    default:
        throw std::invalid_argument(
            "dno_time_integrate: unsupported time integration method");
    }
}
