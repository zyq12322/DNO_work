#include "DNO_time_integral.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    TimeIntegrationMethod method = TimeIntegrationMethod::RK45Adaptive;
    bool has_dt = false;
    double dt_arg = 0.0;
    bool has_t_end = false;
    double t_end_arg = 0.0;
    std::string out_dir;

    auto usage = [](const char* prog) {
        std::cerr << "用法: " << prog
                  << " [--method rk45|rk4] [--dt 步长] [--t-end 终止时刻]"
                     " [--output-dir 结果目录]\n";
    };

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next_value = [&]() -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("缺少参数值: " + arg);
                }
                return argv[++i];
            };
            if (arg == "--method") {
                const std::string v = next_value();
                if (v == "rk45" || v == "rk45_adaptive") {
                    method = TimeIntegrationMethod::RK45Adaptive;
                } else if (v == "rk4" || v == "rk4_fixed") {
                    method = TimeIntegrationMethod::RK4Fixed;
                } else {
                    throw std::invalid_argument("未知方法: " + v);
                }
            } else if (arg == "--dt") {
                dt_arg = std::stod(next_value());
                has_dt = true;
            } else if (arg == "--t-end") {
                t_end_arg = std::stod(next_value());
                has_t_end = true;
            } else if (arg == "--output-dir") {
                out_dir = next_value();
            } else if (arg == "--help" || arg == "-h") {
                usage(argv[0]);
                return 0;
            } else {
                throw std::invalid_argument("未知选项: " + arg);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "参数错误: " << e.what() << "\n";
        usage(argv[0]);
        return 2;
    }

    const double dt_init = has_dt ? dt_arg
        : (method == TimeIntegrationMethod::RK4Fixed ? 2e-3 : 1e-4);
    const double t_end = has_t_end ? t_end_arg : 5.0;
    if (dt_init <= 0.0) {
        std::cerr << "参数错误: dt 必须为正数\n";
        return 2;
    }
    if (t_end <= 0.0) {
        std::cerr << "参数错误: t-end 必须为正数\n";
        return 2;
    }
    const size_t N = 4096;
    const double L = 64.0 * M_PI;
    const double dx = L / N;
    const double a = 0.1;
    const double g = 9.81;
    const double k = 1.0;
    const double h = 11.0; // actual depth
    const double mean_depth = 10.0;
    // linear dispersion relation
    const double omega = std::sqrt(g * k * std::tanh(k * h));
    const double period = 2 * M_PI / omega;
    const double H_gT2 = 2 * a / g / period / period;
    const double d_gT2 = h / g / period / period;
    std::cout << std::scientific << std::setprecision(6);
    std::cout << "period = " << period << " s\n";
    std::cout << "H/(gT^2) = " << H_gT2 << "\n";
    std::cout << "d/(gT^2) = " << d_gT2 << "\n";
    std::cout << "method = "
              << (method == TimeIntegrationMethod::RK4Fixed ? "RK4 fixed" : "RK45 adaptive")
              << "\n";

    // 1. 全局 FFT / Dealiaser（本模块依赖它们）
    fft_obj   = std::make_unique<fft_op>(N);
    dealiaser = std::make_unique<Dealiaser>(N);

    // 2. 角波数轴
    std::vector<double> x_grid = linspace(0, L, N, false);
    std::vector<double> freq = fftfreq(N, dx);
    std::vector<double> k_axis(N);
    for (size_t i = 0; i < N; ++i) k_axis[i] = 2.0 * M_PI * freq[i];

    // 3. DNO order
    g_cfg.M = 5;
    g_cfg.Mb = 5;

    // 4. 初始 η、ξ
    std::vector<double> eta_phy(N), xi_phy(N);

    // // initial condition - Airy wave
    // for (size_t i = 0; i < N; ++i) {
    //     eta_phy[i] = a * std::cos(k * x_grid[i]);
    //     xi_phy[i]  = a * g / omega * std::cosh(k * (eta_phy[i] + h))
    //                / std::cosh(k * h) * std::sin(k * x_grid[i]);
    // }

    // ---- 初始条件：Stokes 二阶波（严格依据提供的图片公式），t = 0 ----
    // 波面 theta = kx - wt，在 t = 0 时 theta = kx
    const double sigma = std::tanh(k * h);
    const double sh = std::sinh(k * h);
    
    // 1. 计算 eta 的三个部分
    // 常数项（平均水位下降 / set-down）
    const double eta0 = - (k * a * a) / (2.0 * std::sinh(2.0 * k * h)); 
    
    // 二阶谐波系数
    const double eta2_coef = (k * a * a / 4.0) * (3.0 - sigma * sigma) / (sigma * sigma * sigma);

    // 2. 计算势 xi 的系数
    // 一阶势系数
    const double xi1_coef = a * g / omega;
    // 二阶势系数：注意分母是 8 * sinh^4(kd)
    const double xi2_coef = (3.0 * a * a * omega) / (8.0 * std::pow(sh, 4)); 

    for (size_t i = 0; i < N; ++i) {
        const double theta = k * x_grid[i];      // t = 0

        // η：常数项 + 一阶 + 二阶
        eta_phy[i] = eta0 
                   + a * std::cos(theta)
                   + eta2_coef * std::cos(2.0 * theta);

        // ξ (即表面势 Φ|_{z=η})：一阶 + 二阶
        // 注意图中的 z+d，这里的 z 是自由表面高程 eta，d 是水深 h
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
    }

    // 放入初始条件，在积分器中会随时间更新
    DNOState state;
    state.eta_hat = fft_obj->fft(double_to_complex_real(eta_phy));
    state.xi_hat  = fft_obj->fft(double_to_complex_real(xi_phy));

    g_cfg.h0            = mean_depth;
    g_cfg.g             = g;
    g_cfg.dealias = true;
    g_cfg.x_axis        = x_grid;
    g_cfg.k_axis        = k_axis;
    // 计算最大波数
    if (k_axis.empty()) throw std::runtime_error("k_axis is empty");
    g_cfg.k_max = std::abs(*std::max_element(
        k_axis.begin(), k_axis.end(),
        [](double a, double b) { return std::abs(a) < std::abs(b); }));

    // 5. β、γ 时间回调（示例：β 有微小周期起伏）
    // 5. β、γ 时间回调：底部为随时间平滑上升的高斯突起，最终稳定
    //
    //    β(x,t) = (mean_depth - h) + A(t) * exp(-((x-x0)/σ)^2)
    //    γ(x,t) = dA/dt   * exp(-((x-x0)/σ)^2)
    //
    //    A(t)   = A∞/2 * (1 + tanh((t - t_r)/τ))
    //    A'(t)  = A∞/(2τ) * sech^2((t - t_r)/τ)
    //
    // const double A_inf   = 1.0;         // 突起最终高度
    // const double sigma_b = 0.8;         // 高斯宽度 (rad)
    // const double x0_b    = L / 2.0;        // 突起中心
    // const double t_r     = 0.2;         // 上升半程时刻
    // const double tau_b   = 0.05;         // 上升时间尺度

    // g_cfg.bc_func = [&, A_inf, sigma_b, x0_b, t_r, tau_b](
    //                 double t,
    //                 std::vector<std::complex<double>>& beta_hat,
    //                 std::vector<std::complex<double>>& gamma_hat) {
    //     // A(t) 与 A'(t)
    //     const double s     = (t - t_r) / tau_b;
    //     const double th    = std::tanh(s);
    //     const double sech2 = 1.0 - th * th;             // sech²(s)

    //     const double A     = 0.5 * A_inf * (1.0 + th);
    //     const double dA_dt = 0.5 * A_inf * sech2 / tau_b;

    //     std::vector<double> b_phy(N), g_phy(N);
    //     for (size_t i = 0; i < N; ++i) {
    //         const double u     = (x_grid[i] - x0_b) / sigma_b;
    //         const double gauss = std::exp(-u * u);

    //         b_phy[i] = -1 + A     * gauss;
    //         g_phy[i] = dA_dt * gauss;
    //     }

    //     beta_hat  = fft_obj->fft(double_to_complex_real(b_phy));
    //     gamma_hat = fft_obj->fft(double_to_complex_real(g_phy));
    // };


    // 平坦底部：beta 为常数，只做一次 FFT
    const DNOVec beta0 = fft_obj->fft(
        double_to_complex_real(std::vector<double>(N, mean_depth - h)));
    g_cfg.bc_func = [&beta0](double, DNOVec& beta_hat, DNOVec& gamma_hat) {
        beta_hat = beta0;
        std::fill(gamma_hat.begin(), gamma_hat.end(), DNOComp(0.0, 0.0));
    };
    
    // g_cfg.bc_func = [&](double t,
    //                 std::vector<std::complex<double>>& beta_hat,
    //                 std::vector<std::complex<double>>& gamma_hat) {
    //     std::vector<double> b_phy(N), g_phy(N);
    //     for (size_t i = 0; i < N; ++i) {
    //         b_phy[i] = (mean_depth - h)
    //                  + 0.01 * std::sin(0.3 * t) * std::cos(k * x_grid[i]);
    //         g_phy[i] = 0.01 * 0.3 * std::cos(0.3 * t) * std::cos(k * x_grid[i]);
    //     }
    //     beta_hat  = fft_obj->fft(double_to_complex_real(b_phy));
    //     gamma_hat = fft_obj->fft(double_to_complex_real(g_phy));
    // };

    // 5.5 输出记录：每 out_dt 时间单位写出一次 η、ξ、β，Ek/Ep/I/V
    g_cfg.out_on  = true;
    g_cfg.out_dt = 0.01;
    g_cfg.eta_file  = "eta.txt";
    g_cfg.xi_file   = "xi.txt";
    g_cfg.beta_file = "beta.txt";
    g_cfg.evi_file = "EVI.txt";

    if (!out_dir.empty()) {
        std::filesystem::create_directories(out_dir);
        const std::filesystem::path dir(out_dir);
        g_cfg.eta_file  = (dir / "eta.txt").string();
        g_cfg.xi_file   = (dir / "xi.txt").string();
        g_cfg.beta_file = (dir / "beta.txt").string();
        g_cfg.evi_file  = (dir / "EVI.txt").string();
    }

    // 模拟开始时刻与终止时刻(s)
    g_cfg.t0 = 0.0;
    g_cfg.t_end = t_end;

    // 滤波器参数配置
    g_filter.type = LowPassType::Exponential;
    g_filter.k_cut = 1.0 * g_cfg.k_max;
    g_filter.width = 1.0;
    g_filter.alpha = 36.0;
    g_filter.m = 36.0;

    recorder = std::make_unique<DNOOutputRecorder>();

    // 6. 时间推进
    const auto start = std::chrono::steady_clock::now();
    const size_t steps = dno_time_integrate(
        state,
        /*dt_init=*/dt_init,
        /*filter_dt=*/0.01,
        /*rtol=*/5e-12,
        /*atol=*/1e-12,
        /*max_steps=*/1000000,
        /*method=*/method);
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();

    std::cout << (method == TimeIntegrationMethod::RK4Fixed
                      ? "Completed steps: "
                      : "Accepted steps: ")
              << steps << "\n";
    std::cout << "Elapsed time: " << elapsed << " s\n";
    return 0;
}