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
                    g_cfg.method = TimeIntegrationMethod::RK45Adaptive;
                } else if (v == "rk4" || v == "rk4_fixed") {
                    g_cfg.method = TimeIntegrationMethod::RK4Fixed;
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

    if (has_dt) {
        g_cfg.dt_init = dt_arg;
    } else {
        // 未指定 --dt 时按积分方法选择默认步长。
        switch (g_cfg.method) {
        case TimeIntegrationMethod::RK45Adaptive:
            g_cfg.dt_init = 1e-4;
            break;
        case TimeIntegrationMethod::RK4Fixed:
            g_cfg.dt_init = 2e-3;
            break;
        default:
            throw std::invalid_argument("unsupported time integration method");
        }
    }
    const double t_end = has_t_end ? t_end_arg : 5.0;
    if (g_cfg.dt_init <= 0.0) {
        std::cerr << "参数错误: dt 必须为正数\n";
        return 2;
    }
    if (t_end <= 0.0) {
        std::cerr << "参数错误: t-end 必须为正数\n";
        return 2;
    }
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
    std::cout << std::scientific << std::setprecision(6);
    std::cout << "period = " << period << " s\n";
    std::cout << "H/(gT^2) = " << H_gT2 << "\n";
    std::cout << "d/(gT^2) = " << d_gT2 << "\n";
    // 根据积分方法选择方法名和步数标签；新增方法时在 switch 中补充。
    const char* step_label = nullptr;
    switch (g_cfg.method) {
    case TimeIntegrationMethod::RK45Adaptive:
        std::cout << "method = RK45 adaptive\n";
        step_label = "Accepted steps: ";
        break;
    case TimeIntegrationMethod::RK4Fixed:
        std::cout << "method = RK4 fixed\n";
        step_label = "Completed steps: ";
        break;
    default:
        throw std::runtime_error("unsupported time integration method");
    }

    // 1. 全局 FFT / Dealiaser 对象
    fft_obj   = std::make_unique<fft_op>(N);
    dealiaser = std::make_unique<Dealiaser>(N);

    // 2. 物理网格与角波数轴
    std::vector<double> x_grid = linspace(0, L, N, false);
    std::vector<double> freq = fftfreq(N, dx);
    std::vector<double> k_axis(N);
    for (size_t i = 0; i < N; ++i) k_axis[i] = 2.0 * M_PI * freq[i];

    // 3. DNO 展开阶数：M 为自由面阶数，Mb 为底部阶数
    g_cfg.M = 5;
    g_cfg.Mb = 5;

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
    }

    // 将初始条件转换为 Fourier 系数
    DNOState state;
    state.eta_hat = fft_obj->fft(double_to_complex_real(eta_phy));
    state.xi_hat  = fft_obj->fft(double_to_complex_real(xi_phy));

    // 平均水深 h0 = mean_depth = 10，实际水深 h = 11；
    // 平坦底部的底部位移 beta = h0 - h = -1。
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

    // 5. 底部时间回调 beta(t)、gamma(t)
    // 当前为平坦底部：beta = h0 - h = mean_depth - h = -1（常数），
    // gamma = d beta/dt = 0。beta0 只做一次 FFT，回调只复制它并将 gamma 清零。
    const DNOVec beta0 = fft_obj->fft(
        double_to_complex_real(std::vector<double>(N, mean_depth - h)));
    g_cfg.bc_func = [&beta0](double, DNOVec& beta_hat, DNOVec& gamma_hat) {
        beta_hat = beta0;
        std::fill(gamma_hat.begin(), gamma_hat.end(), DNOComp(0.0, 0.0));
    };
    
    // 6. 输出记录：每 out_dt 写出一次 η、ξ、β，以及 EVI 能量/动量/体积数据
    g_cfg.out_on  = true;
    g_cfg.out_dt = 0.01;
    g_cfg.eta_file  = "eta.txt";
    g_cfg.xi_file   = "xi.txt";
    g_cfg.beta_file = "beta.txt";
    g_cfg.evi_file = "EVI.txt";

    // 如果命令行指定了输出目录，将四个输出文件放到该目录下。
    if (!out_dir.empty()) {
        std::filesystem::create_directories(out_dir);
        const std::filesystem::path dir(out_dir);
        g_cfg.eta_file  = (dir / "eta.txt").string();
        g_cfg.xi_file   = (dir / "xi.txt").string();
        g_cfg.beta_file = (dir / "beta.txt").string();
        g_cfg.evi_file  = (dir / "EVI.txt").string();
    }

    // 积分时间区间（秒）
    g_cfg.t0 = 0.0;
    g_cfg.t_end = t_end;

    // 低通滤波器参数（当前使用 Exponential 类型）
    g_filter.type = LowPassType::Exponential;
    g_filter.k_cut = 1.0 * g_cfg.k_max;
    g_filter.width = 1.0;
    g_filter.alpha = 36.0;
    g_filter.m = 36.0;

    recorder = std::make_unique<DNOOutputRecorder>();

    // 7. 时间推进：参数保存在 g_cfg 中，接口只需要状态。
    g_cfg.filter_dt = 0.01;
    g_cfg.rtol = 5e-12;
    g_cfg.atol = 1e-12;
    g_cfg.max_steps = 1000000;

    const auto start = std::chrono::steady_clock::now();
    const size_t steps = dno_time_integrate(state);
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();

    std::cout << step_label << steps << "\n";
    std::cout << "Elapsed time: " << elapsed << " s\n";
    return 0;
}