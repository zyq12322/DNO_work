#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <string>
#include "DNO_calc_OE.h"

// Convergence check for the DNO operator on a first-order Airy wave.
// M is the free-surface expansion order and Mb is the bottom expansion order.
// For every (M, Mb) the computed G is compared with the exact Airy-wave G.
// Both dealiasing settings are scanned; tables are written in the current
// working directory to:
//   dno_error_results_non_dealiased.txt
//   dno_error_results_dealiased.txt
// Output columns: M, Mb, RMSE, Relative_L2.

int main() {
    // total number of points
    size_t N = 64;
    // length of computational domain
    const double L = 2.0 * M_PI;          // 物理域长度
    // delta x
    double dx = L / N;
    // Airy wave amplitude
    double a = 0.1;
    // gravity
    double g = 9.81;
    // wave number
    double k = 1;
    // actual water depth
    double h = 11;
    // DNO mean depth h0
    double mean_depth = 10;
    // angular frequency
    double omega = std::sqrt(g * k * std::tanh(k * h));

    // construct global FFT / Dealiaser object
    fft_obj   = std::make_unique<fft_op>(N);
    dealiaser = std::make_unique<Dealiaser>(N);   // 1D

    // x grid
    std::vector<double> x_grid = linspace(0, L, N, false);
    // k grid
    std::vector<double> freq_grid = fftfreq(N, dx);        // 空间频率，单位 1/m
    std::vector<double> k_grid(N);
    for (size_t i = 0; i < N; ++i) {
        k_grid[i] = 2.0 * M_PI * freq_grid[i]; // 角波数，单位 rad/m
    }
    // eta
    std::vector<double> eta_real(N);
    for (size_t i = 0; i < N; ++i) {
        eta_real[i] = a * std::cos(k * x_grid[i]);
    }
    std::vector<std::complex<double>> eta_hat = fft_obj->fft(double_to_complex_real(eta_real));
    // xi: velocity potential on the free surface
    std::vector<double> xi_real(N);
    for (size_t i = 0; i < N; ++i) {
        xi_real[i] = a * g / omega * std::cosh(k * (eta_real[i] + h)) / std::cosh(k * h) * std::sin(k * x_grid[i]);
    }
    std::vector<std::complex<double>> xi_hat = fft_obj->fft(double_to_complex_real(xi_real));
    // exact G for the Airy wave
    std::vector<double> GE_real(N);
    for (size_t i = 0; i < N; ++i) {
        GE_real[i] = a * g / omega / std::cosh(k * h) * ( k * std::sinh(k * (eta_real[i] + h)) * std::sin(k * x_grid[i])
                    + a * k * std::sin(k * x_grid[i]) * k * std::cosh(k * (eta_real[i] + h)) * std::cos(k * x_grid[i]) );
    }
    std::vector<std::complex<double>> GE_hat = fft_obj->fft(double_to_complex_real(GE_real));

    // beta (flat bottom)
    std::vector<double> beta_real(N, mean_depth - h);
    std::vector<std::complex<double>> beta_hat = fft_obj->fft(double_to_complex_real(beta_real));
    // gamma = d beta/dt (zero for a flat bottom)
    std::vector<std::complex<double>> gamma_hat(N, std::complex<double>(0.0, 0.0));

    g_cfg.h0 = mean_depth;
    g_cfg.g = g;
    g_cfg.k_axis = k_grid;
    g_cfg.x_axis = x_grid;
    // Scan M and Mb for both dealiasing settings.
    const int M_MAX = 15;
    const std::vector<int> Mb_list = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    std::vector<std::complex<double>> GC_hat(N);

    for (bool dealias : {false, true}) {
        g_cfg.dealias = dealias;
        const char* fname = dealias
            ? "dno_error_results_dealiased.txt"
            : "dno_error_results_non_dealiased.txt";
        std::ofstream fout(fname);
        fout << "# M  Mb  RMSE  Relative_L2\n";

        for (int mb : Mb_list) {
            for (int m = 0; m <= M_MAX; ++m) {
                g_cfg.M = m;
                g_cfg.Mb = mb;

                init_DNO_workspace_2d(eta_hat, beta_hat);
                partial_eta_partial_t_2d(0, xi_hat, gamma_hat, GC_hat);

                auto [rmse, rel_err] = compute_l2_error(GC_hat, GE_hat);

                fout << m << "  " << mb << "  "
                     << std::scientific << std::setprecision(8)
                     << rmse << "  " << rel_err << '\n';

                std::cout << (dealias ? "[dealias] " : "[no-dealias] ")
                          << "M = " << m << "  Mb = " << mb
                          << "  RMSE = " << rmse
                          << "  Relative_L2 = " << rel_err << '\n';
            }
        }
        fout.close();
        std::cout << "Results written to " << fname << '\n';
    }
    return 0;
}