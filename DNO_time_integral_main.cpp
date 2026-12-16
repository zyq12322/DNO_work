#include "DNO_time_integral.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

int main() {
    // 1. 基本参数
    const size_t N = 4096;                 // 空间网格点数
    const double L = 64.0 * M_PI;          // 计算域长度
    const double dx = L / N;               // 网格间距
    const double a = 0.1;                  // 一阶波幅
    const double g = 9.81;                 // 重力加速度
    const double k = 1.0;                  // 波数
    const double h = 11.0;                 // 实际水深
    const double mean_depth = 10.0;        // DNO 平均水深 h0
    // 线性色散关系
    const double omega = std::sqrt(g * k * std::tanh(k * h));
    const double period = 2 * M_PI / omega;
    const double H_gT2 = 2 * a / g / period / period;
    const double d_gT2 = h / g / period / period;
    const double c_p = omega / k;
    const double c_g = omega / k * (0.5 + k * h / std::sinh(2 * k * h));  

    // 2. 全局 FFT / Dealiaser 对象
    fft_obj   = std::make_unique<fft_op>(N);
    dealiaser = std::make_unique<Dealiaser>(N);

    // 3. 物理网格与角波数轴
    std::vector<double> x_grid = linspace(0, L, N, false);
    std::vector<double> freq = fftfreq(N, dx);
    std::vector<double> k_axis(N);
    for (size_t i = 0; i < N; ++i) k_axis[i] = 2.0 * M_PI * freq[i];

    // 4. 初始条件（Stokes 二阶波，t = 0）
    std::vector<double> eta_phy(N), xi_phy(N);

    // 相位 θ = kx - ωt；t = 0 时 θ = kx
    const double sigma = std::tanh(k * h);
    const double sh = std::sinh(k * h);

    // eta = 常数项 + 一阶谐波 + 二阶谐波
    // 常数项（平均水位下降 / set-down）
    const double eta0 = - (k * a * a) / (2.0 * std::sinh(2.0 * k * h));

    // 二阶谐波系数
    const double eta2_coef = (k * a * a / 4.0) * (3.0 - sigma * sigma) / (sigma * sigma * sigma);

    // 势 ξ 的系数
    // 一阶势系数
    const double xi1_coef = a * g / omega;
    // 二阶势系数：分母为 8 sinh^4(kh)
    const double xi2_coef = (3.0 * a * a * omega) / (8.0 * std::pow(sh, 4));

    for (size_t i = 0; i < N; ++i) {
        const double theta = k * x_grid[i];      // t = 0 时 θ = kx

        // η：常数项 + 一阶 + 二阶
        eta_phy[i] = eta0
                   + a * std::cos(theta)
                   + eta2_coef * std::cos(2.0 * theta);
        

        // ξ（自由表面势 Φ|_{z=η}）：一阶 + 二阶
        // z = η 为自由表面高程，水深取 h
        const double z_plus_d = eta_phy[i] + h;

        // 一阶 Airy 势
        const double xi1 = xi1_coef
                         * std::cosh(k * z_plus_d) / std::cosh(k * h)
                         * std::sin(theta);

        // 二阶 Stokes 势
        const double xi2 = xi2_coef
                         * std::cosh(2.0 * k * z_plus_d)
                         * std::sin(2.0 * theta);

        xi_phy[i] = xi1 + xi2;

        // 加高斯窗
        eta_phy[i] = eta_phy[i] * std::exp(- std::pow((theta-L/2.0)/22.0, 36.0) );
        xi_phy[i] = xi_phy[i] * std::exp(- std::pow((theta-L/2.0)/22.0, 36.0) );
    }
    // 循环前移保证周期性
    const size_t shift = 1536;
    std::rotate(eta_phy.begin(), eta_phy.begin() + shift, eta_phy.end());
    std::rotate(xi_phy.begin(),  xi_phy.begin()  + shift, xi_phy.end());

    // 将初始条件转换为 Fourier 系数
    DNOState state;
    state.eta_hat = fft_obj->fft(double_to_complex_real(eta_phy));
    state.xi_hat  = fft_obj->fft(double_to_complex_real(xi_phy));

    // 5. 底部数据（平坦底部）
    // 平均水深 h0 = mean_depth = 10，实际水深 h = 11；
    // 平坦底部的底部位移 beta = h0 - h = -1，gamma = d beta/dt = 0。
    // beta0 只做一次 FFT，回调只复制它并将 gamma 清零。
    std::vector<double> beta0_phy(N);
    for (size_t i = 0; i < N; ++i) {
        const double theta = k / 2.0 * x_grid[i];
        beta0_phy[i] = std::sin(theta) * std::exp(- std::pow((theta-L/4.0)/12.0, 36.0) );
    }
    const DNOVec beta0 = fft_obj->fft(
        double_to_complex_real(beta0_phy));
    

    // 6. 全局配置：g_cfg、g_filter、recorder
    // g_cfg
    g_cfg.h0        = mean_depth;
    g_cfg.g         = g;
    g_cfg.M         = 5;
    g_cfg.Mb        = 5;
    g_cfg.dealias   = true;
    g_cfg.t0        = 0.0;
    g_cfg.t_end     = 50.0;
    g_cfg.x_axis    = x_grid;
    g_cfg.k_axis    = k_axis;
    g_cfg.k_max     = std::abs(*std::max_element(
        k_axis.begin(), k_axis.end(),
        [](double a, double b) { return std::abs(a) < std::abs(b); }));
    g_cfg.bc_func   = [&beta0](double, DNOVec& beta_hat, DNOVec& gamma_hat) {
        beta_hat = beta0;
        std::fill(gamma_hat.begin(), gamma_hat.end(), DNOComp(0.0, 0.0));
    };
    g_cfg.dt_init   = 2e-3;
    g_cfg.filter_dt = 0.01;
    g_cfg.rtol      = 5e-12;
    g_cfg.atol      = 1e-12;
    g_cfg.max_steps = 1000000;
    g_cfg.method    = TimeIntegrationMethod::RK4Fixed;
    g_cfg.out_on    = true;
    g_cfg.out_dt    = 0.01;
    g_cfg.eta_file  = "results/eta.txt";
    g_cfg.xi_file   = "results/xi.txt";
    g_cfg.beta_file = "results/beta.txt";
    g_cfg.evi_file  = "results/EVI.txt";

    // g_filter
    g_filter.type  = LowPassType::Exponential;
    g_filter.k_cut = 1.0 * g_cfg.k_max;
    g_filter.width = 1.0;
    g_filter.alpha = 36.0;
    g_filter.m     = 36.0;
    g_filter.order = 2.0; // Exponential 类型不使用，显式给出默认值

    // recorder
    recorder = std::make_unique<DNOOutputRecorder>();

    // 7. 全局配置输出
    const char* step_label = nullptr;

    std::cout << "\n===== 全局配置 =====\n";
    std::cout << std::scientific << std::setprecision(6);
    std::cout << "period = " << period << " s\n";
    std::cout << "omega = " << omega << " s^-1\n";
    std::cout << "wave_number = " << k << " m^-1\n";
    std::cout << "c = " << c_p << " m/s\n";
    std::cout << "c_g = " << c_g << " m/s\n";
    std::cout << "H/(gT^2) = " << H_gT2 << "\n";
    std::cout << "d/(gT^2) = " << d_gT2 << "\n";
    std::cout << "CFL = " << c_p * g_cfg.dt_init / dx << "\n";
    std::cout << "[g_cfg]\n";
    std::cout << "  h0          = " << g_cfg.h0 << "\n";
    std::cout << "  g           = " << g_cfg.g << "\n";
    std::cout << "  M           = " << g_cfg.M << "\n";
    std::cout << "  Mb          = " << g_cfg.Mb << "\n";
    std::cout << "  dealias     = " << (g_cfg.dealias ? "true" : "false") << "\n";
    std::cout << "  t0          = " << g_cfg.t0 << "\n";
    std::cout << "  t_end       = " << g_cfg.t_end << "\n";
    std::cout << "  x_axis      = N=" << g_cfg.x_axis.size()
              << ", x[0]=" << g_cfg.x_axis.front()
              << ", x[N-1]=" << g_cfg.x_axis.back() << "\n";
    std::cout << "  k_axis      = N=" << g_cfg.k_axis.size()
              << ", k[0]=" << g_cfg.k_axis.front()
              << ", k[N-1]=" << g_cfg.k_axis.back() << "\n";
    std::cout << "  k_max       = " << g_cfg.k_max << "\n";
    std::cout << "  bc_func     = " << (g_cfg.bc_func ? "set" : "not set") << "\n";
    std::cout << "  dt_init     = " << g_cfg.dt_init << "\n";
    std::cout << "  filter_dt   = " << g_cfg.filter_dt << "\n";
    std::cout << "  rtol        = " << g_cfg.rtol << "\n";
    std::cout << "  atol        = " << g_cfg.atol << "\n";
    std::cout << "  max_steps   = " << g_cfg.max_steps << "\n";
    std::cout << "  method      = ";
    switch (g_cfg.method) {
    case TimeIntegrationMethod::RK45Adaptive:
        std::cout << "RK45 adaptive";
        step_label = "Accepted steps: ";
        break;
    case TimeIntegrationMethod::RK4Fixed:
        std::cout << "RK4 fixed";
        step_label = "Completed steps: ";
        break;
    default:
        throw std::runtime_error("unsupported time integration method");
    }
    std::cout << "\n";
    std::cout << "  out_on      = " << (g_cfg.out_on ? "true" : "false") << "\n";
    std::cout << "  out_dt      = " << g_cfg.out_dt << "\n";
    std::cout << "  eta_file    = " << g_cfg.eta_file << "\n";
    std::cout << "  xi_file     = " << g_cfg.xi_file << "\n";
    std::cout << "  beta_file   = " << g_cfg.beta_file << "\n";
    std::cout << "  evi_file    = " << g_cfg.evi_file << "\n";

    std::cout << "[g_filter]\n";
    std::cout << "  type        = ";
    switch (g_filter.type) {
    case LowPassType::Ideal:
        std::cout << "Ideal";
        break;
    case LowPassType::Exponential:
        std::cout << "Exponential";
        break;
    case LowPassType::Gaussian:
        std::cout << "Gaussian";
        break;
    case LowPassType::FivePoint:
        std::cout << "FivePoint";
        break;
    case LowPassType::Butterworth:
        std::cout << "Butterworth";
        break;
    default:
        throw std::runtime_error("unsupported low-pass filter type");
    }
    std::cout << "\n";
    std::cout << "  k_cut       = " << g_filter.k_cut << "\n";
    std::cout << "  width       = " << g_filter.width << "\n";
    std::cout << "  alpha       = " << g_filter.alpha << "\n";
    std::cout << "  m           = " << g_filter.m << "\n";
    std::cout << "  order       = " << g_filter.order << "\n";

    std::cout << "[recorder]\n";
    std::cout << "  initialized = " << (recorder ? "true" : "false") << "\n";
    std::cout << "  enabled     = " << ((recorder && recorder->enabled()) ? "true" : "false") << "\n";
    std::cout << "  next_t      = " << (recorder ? recorder->next_time() : 0.0) << "\n";
    std::cout << "  out_dt      = " << g_cfg.out_dt << "\n";
    std::cout << "  eta_file    = " << g_cfg.eta_file << "\n";
    std::cout << "  xi_file     = " << g_cfg.xi_file << "\n";
    std::cout << "  beta_file   = " << g_cfg.beta_file << "\n";
    std::cout << "  evi_file    = " << g_cfg.evi_file << "\n";

    // 8. 时间推进

    const auto start = std::chrono::steady_clock::now();
    const size_t steps = dno_time_integrate(state);
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();

    std::cout << step_label << steps << "\n";
    std::cout << "Elapsed time: " << elapsed << " s\n";
    return 0;
}
