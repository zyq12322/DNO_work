#include "DNO_output_control.h"

#include <algorithm>
#include <iomanip>
#include <stdexcept>

std::unique_ptr<DNOOutputRecorder> recorder;

// Open the output files and write their headers if recording is enabled.
DNOOutputRecorder::DNOOutputRecorder()
{
    if (!g_cfg.out_on) return;

    // out_on is the only enable switch; the interval and grid must be valid.
    if (g_cfg.out_dt <= 0.0) {
        throw std::invalid_argument(
            "DNOOutputRecorder: g_cfg.out_dt must be positive when g_cfg.out_on is true");
    }
    if (g_cfg.x_axis.empty()) {
        throw std::invalid_argument(
            "DNOOutputRecorder: g_cfg.x_axis must not be empty when g_cfg.out_on is true");
    }

    if (!fft_obj || !dealiaser) {
        throw std::runtime_error(
            "DNOOutputRecorder: fft_obj or dealiaser is not initialized");
    }

    eta_out.open(g_cfg.eta_file);
    xi_out.open(g_cfg.xi_file);
    beta_out.open(g_cfg.beta_file);
    evi_out.open(g_cfg.evi_file);
    if (!eta_out || !xi_out || !beta_out || !evi_out) {
        throw std::runtime_error(
            "DNOOutputRecorder: cannot open output files");
    }

    // Preallocate the shared working buffers.
    g_buf.resize(g_cfg.x_axis.size());

    eta_out << std::setprecision(16);
    xi_out << std::setprecision(16);
    beta_out << std::setprecision(16);
    evi_out << std::setprecision(16);

    eta_out << 0;
    xi_out << 0;
    beta_out << 0;
    for (double x : g_cfg.x_axis) {
        eta_out << "," << x;
        xi_out << "," << x;
        beta_out << "," << x;
    }
    eta_out << "\n";
    xi_out << "\n";
    beta_out << "\n";

    next_t = g_cfg.t0;
}

void DNOOutputRecorder::record(
    double t,
    const std::vector<std::complex<double>>& eta_hat,
    const std::vector<std::complex<double>>& xi_hat)
{
    if (!g_cfg.out_on) return;

    const size_t N = g_cfg.x_axis.size();
    if (eta_hat.size() != N || xi_hat.size() != N
        || g_cfg.k_axis.size() != N) {
        throw std::invalid_argument(
            "DNOOutputRecorder::record: input size mismatch with x_axis");
    }
    if (!fft_obj || !dealiaser) {
        throw std::runtime_error(
            "DNOOutputRecorder::record: fft_obj or dealiaser is not initialized");
    }
    if (!g_cfg.bc_func) {
        throw std::runtime_error(
            "DNOOutputRecorder::record: bc_func is not set");
    }

    auto& b = g_buf;
    b.resize(N);

    std::fill(b.beta_hat.begin(), b.beta_hat.end(), DNOComp(0.0, 0.0));
    std::fill(b.gamma_hat.begin(), b.gamma_hat.end(), DNOComp(0.0, 0.0));
    g_cfg.bc_func(t, b.beta_hat, b.gamma_hat);

    // Refresh the operator workspace for the diagnostic G = d eta/dt.
    init_DNO_workspace_2d(eta_hat, b.beta_hat);

    b.eta_phy = fft_obj->ifft(eta_hat);
    b.xi_phy = fft_obj->ifft(xi_hat);
    b.beta_phy = fft_obj->ifft(b.beta_hat);

    partial_eta_partial_t_2d(t, xi_hat, b.gamma_hat, b.G_hat);

    for (size_t i = 0; i < N; ++i) {
        b.eta_x_hat[i] = ImUnit * g_cfg.k_axis[i] * eta_hat[i];
    }

    // Energy diagnostics:
    //   Ek = 0.5 * integral(xi * G dx)
    //   Ep = 0.5 * g * integral(eta^2 dx)
    //   I  = integral(xi * eta_x dx)
    //   V  = integral((eta - beta + h0) dx)
    // Products are formed with mul_hat and follow g_cfg.dealias.

    // Kinetic energy integrand
    mul_hat(b.tmp1, xi_hat, b.G_hat);
    b.tmp2 = fft_obj->ifft(b.tmp1);
    for (size_t i = 0; i < N; ++i) {
        b.f_Ek[i] = 0.5 * b.tmp2[i].real();
    }

    // Potential energy integrand
    mul_hat(b.tmp1, eta_hat, eta_hat);
    b.tmp2 = fft_obj->ifft(b.tmp1);
    for (size_t i = 0; i < N; ++i) {
        b.f_Ep[i] = 0.5 * g_cfg.g * b.tmp2[i].real();
    }

    // Momentum integrand
    mul_hat(b.tmp1, xi_hat, b.eta_x_hat);
    b.tmp2 = fft_obj->ifft(b.tmp1);
    for (size_t i = 0; i < N; ++i) {
        b.f_I[i] = b.tmp2[i].real();
    }

    // Volume integrand
    for (size_t i = 0; i < N; ++i) {
        b.f_V[i] = b.eta_phy[i].real()
                 - b.beta_phy[i].real()
                 + g_cfg.h0;
    }

    // Periodic trapezoidal quadrature is spectrally accurate for smooth periodic fields.
    const double dx = g_cfg.x_axis[1] - g_cfg.x_axis[0];
    const QuadMethod qm = QuadMethod::PeriodicTrap;

    const double Ek = integrate(b.f_Ek, dx, qm);
    const double Ep = integrate(b.f_Ep, dx, qm);
    const double I = integrate(b.f_I, dx, qm);
    const double V = integrate(b.f_V, dx, qm);

    eta_out << t;
    xi_out << t;
    beta_out << t;
    evi_out << t;

    for (size_t i = 0; i < N; ++i) {
        eta_out << "," << b.eta_phy[i].real();
        xi_out << "," << b.xi_phy[i].real();
        beta_out << "," << b.beta_phy[i].real();
    }

    evi_out << "," << Ek
            << "," << Ep
            << "," << I
            << "," << V;

    eta_out << "\n";
    xi_out << "\n";
    beta_out << "\n";
    evi_out << "\n";

    eta_out.flush();
    xi_out.flush();
    beta_out.flush();
    evi_out.flush();

    next_t = t + g_cfg.out_dt;
}
