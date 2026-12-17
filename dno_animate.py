#!/usr/bin/env python3
"""
dno_animate.py — 从 DNO 输出文件生成 η–x 与 β–x 的演化视频/动图（单 Y 轴）
                 并可选地在图例中显示每时刻的能量/动量/体积（EVI.txt）

输入：
    eta.txt   自由表面高程
    beta.txt  变底部高程
    EVI.txt   能量/动量/体积时间历程（可选）：每行 t,Ek,Ep,I,V（逗号分隔，无表头）
文件格式（eta.txt / beta.txt）：
    第 1 行：0, x0, x1, ..., x_{N-1}
    后续行：t_i, f(x0), f(x1), ..., f(x_{N-1})

默认输入输出路径都在 results/ 目录下，可通过命令行参数覆盖。

数据清洗：
    逐行读取结果文件，遇到第一行含 NaN/Inf（或格式异常）时停止，
    该行及之后的数据不参与绘图；eta、beta、EVI 取共同稳定时间区间。
    若 eta 同目录存在 xi.txt，也会用其稳定区间约束动画范围（xi 不绘图）。

Y 轴：
    表面动画默认随帧逐步扩展（只统计 x 显示窗口内的数据），避免后期
    大振幅压缩前期小波幅；可用 --ymin/--ymax 固定范围。
    谱动画的纵轴同样随帧逐步扩展。

显示变换：
    η_display = η * eta_scale
    β_display = (β - beta_offset) * beta_scale

默认：
    eta_scale   = 1.0
    beta_offset = β.min()   （把静态基底平移到 0）
    beta_scale  = 1.0
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.lines import Line2D

def eta_hat_kt(x: np.ndarray, eta: np.ndarray):
    """
    对每行 eta[k, :] 做 FFT，返回 (k_axis, eta_hat)。
    k_axis 为角波数 (rad/m)，长度 N，FFTW 顺序（0,+,...,-）。
    eta_hat.shape == eta.shape，复数。
    """
    N = x.size
    dx = x[1] - x[0]
    # 角波数：2π * fftfreq(N, dx)
    k_axis = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    eta_hat = np.fft.fft(eta, axis=1)          # 沿空间轴
    return k_axis, eta_hat

# ---------------------------------------------------------------------
# 数据读取
# ---------------------------------------------------------------------
def _warn_truncated(path: Path, bad_line: int, bad_reason: str,
                    bad_t: float | None, last_t: float | None):
    msg = f"{path}: 第 {bad_line} 行{bad_reason}，该行及之后的数据已忽略"
    if bad_t is not None and np.isfinite(bad_t):
        msg += f"（t={bad_t:.6g}）"
    if last_t is not None:
        msg += f"；保留至 t={last_t:.6g}"
    warnings.warn(msg, stacklevel=2)


def load_wide_table(path: Path):
    """
    读取「宽表」格式：
        第 1 行  : 0, x0, x1, ..., x_{N-1}
        第 k 行  : t_k, f(x0), f(x1), ..., f(x_{N-1})
    返回 (x, t, F)，F.shape == (nt, N)。

    逐行读取；遇到第一行含 NaN/Inf（或列数/格式异常）时停止，
    该行及其后的内容都不再读入。
    """
    with path.open("r", encoding="utf-8") as f:
        header = None
        for line in f:
            if line.strip():
                header = line
                break
        if header is None:
            raise ValueError(f"{path}: 文件为空")

        header_vals = np.fromstring(header, sep=",")
        if (header_vals.size < 2
                or header_vals.size != header.count(",") + 1
                or not np.isfinite(header_vals).all()):
            raise ValueError(f"{path}: 表头格式非法或包含非有限值")
        x = header_vals[1:]
        expected_cols = x.size + 1

        t_list = []
        row_list = []
        bad_line = None
        bad_reason = None
        bad_t = None
        last_t = None

        for lineno, line in enumerate(f, start=2):
            if not line.strip():
                continue
            if line.count(",") != expected_cols - 1:
                bad_line = lineno
                bad_reason = "列数或格式异常"
                break
            row = np.fromstring(line, sep=",")
            if row.size != expected_cols:
                bad_line = lineno
                bad_reason = "含无法解析的数据"
                break
            if not np.isfinite(row).all():
                bad_line = lineno
                bad_reason = "含 NaN/Inf"
                bad_t = float(row[0])
                break
            t_list.append(float(row[0]))
            row_list.append(row[1:])
            last_t = float(row[0])

    if not row_list:
        detail = f"（第 {bad_line} 行{bad_reason}）" if bad_line is not None else ""
        raise ValueError(f"{path}: 没有有效的数据行{detail}")

    if bad_line is not None:
        _warn_truncated(path, bad_line, bad_reason, bad_t, last_t)

    return x, np.asarray(t_list, dtype=float), np.vstack(row_list)


def load_EVI(path: Path):
    """
    读取 EVI.txt：每行 t,Ek,Ep,I,V（5 列，逗号分隔，无表头）。
    逐行读取；遇到第一行含 NaN/Inf（或列数/格式异常）时停止，
    该行及其后的内容都不再读入。
    返回 (t, Ek, Ep, I, V)，五者长度相同。
    """
    rows = []
    bad_line = None
    bad_reason = None
    bad_t = None
    last_t = None

    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            if line.count(",") != 4:
                bad_line = lineno
                bad_reason = "列数或格式异常"
                break
            row = np.fromstring(line, sep=",")
            if row.size != 5:
                bad_line = lineno
                bad_reason = "含无法解析的数据"
                break
            if not np.isfinite(row).all():
                bad_line = lineno
                bad_reason = "含 NaN/Inf"
                bad_t = float(row[0])
                break
            rows.append(row)
            last_t = float(row[0])

    if not rows:
        detail = f"（第 {bad_line} 行{bad_reason}）" if bad_line is not None else ""
        raise ValueError(f"{path}: 没有有效的数据行{detail}")

    if bad_line is not None:
        _warn_truncated(path, bad_line, bad_reason, bad_t, last_t)

    data = np.vstack(rows)
    return data[:, 0], data[:, 1], data[:, 2], data[:, 3], data[:, 4]


def expanding_y_limits(frame_lo: np.ndarray, frame_hi: np.ndarray, pad: float = 0.08):
    """
    计算逐帧扩展的 y 轴范围：第 k 帧包含第 0..k 帧的所有数值。
    这样前期小振幅不会被后期大振幅压扁，同时后续数据也不会被裁掉。
    """
    run_lo = np.minimum.accumulate(np.asarray(frame_lo, dtype=float))
    run_hi = np.maximum.accumulate(np.asarray(frame_hi, dtype=float))
    span = run_hi - run_lo
    span = np.where(span == 0.0, np.maximum(np.abs(run_hi), 1.0), span)
    return run_lo - pad * span, run_hi + pad * span


def _stable_end_from_xi(eta_path: Path, x_ref: np.ndarray) -> float | None:
    """
    若 eta 同目录存在 xi.txt，则返回其有限数据段的结束时刻；
    读不到、x 轴不一致或没有有效行时返回 None（xi 仅用于确定稳定区间，不绘图）。
    """
    xi_path = eta_path.with_name("xi.txt")
    if not xi_path.exists():
        return None
    try:
        if xi_path.resolve() == eta_path.resolve():
            return None
    except OSError:
        pass
    try:
        x_xi, t_xi, _ = load_wide_table(xi_path)
    except (OSError, ValueError) as exc:
        warnings.warn(f"{xi_path}: 读取失败，不用于稳定区间判断（{exc}）")
        return None
    if x_xi.shape != x_ref.shape or not np.allclose(x_xi, x_ref):
        warnings.warn(f"{xi_path}: x 轴与 {eta_path} 不一致，已忽略")
        return None
    return float(t_xi[-1])


def build_spectrum_animation(
    eta_path: Path,
    out_path: Path,
    fps: int = 20,
    dpi: int = 150,
    kmin: float | None = None,
    kmax: float | None = None,
    log_scale: bool = False,
    which: str = "abs",          # "abs" | "real" | "imag"
    t_limit: float | None = None,
):
    """
    绘制 η 的傅里叶系数 |η̂(k,t)|（或实部/虚部）随时间的演化。
    横轴：角波数 k (rad/m)，只画 k >= 0 的一半。
    """
    x, t, eta = load_wide_table(eta_path)

    # 与表面动画共用稳定时间上限；单独运行谱动画时用同目录 xi.txt 约束。
    t_end = float(t[-1])
    if t_limit is not None:
        t_end = min(t_end, float(t_limit))
    else:
        xi_end = _stable_end_from_xi(eta_path, x)
        if xi_end is not None:
            t_end = min(t_end, xi_end)
    keep = t <= t_end + 1e-12 * max(1.0, abs(t_end))
    if not np.all(keep):
        t = t[keep]
        eta = eta[keep]
    if t.size == 0:
        raise ValueError("[spectrum] 没有可用的稳定时间步")

    nt = len(t)
    N = x.size
    print(f"[spectrum] 读取完成：{nt} 个时间步, {N} 个空间点")
    print(f"[spectrum] 稳定时间范围：t ∈ [{t[0]:.6f}, {t[-1]:.6f}]")

    k_axis, eta_hat = eta_hat_kt(x, eta)

    # 只保留 k >= 0 的频点（排除 FFTW 顺序里末尾的 Nyquist 负频率点）
    pos_mask = k_axis >= 0.0
    k_pos = k_axis[pos_mask]
    hat_pos = eta_hat[:, pos_mask]

    dx = x[1] - x[0]
    ep_series = 0.5 * 9.81 * dx * np.sum(np.abs(eta_hat)**2, axis=1) / N
    ep_check = 0.5 * 9.81 * dx * np.sum(eta**2, axis=1)
    print("Parseval 校验 max|ΔEp| =", np.max(np.abs(ep_series - ep_check)))

    if which == "abs":
        data = np.abs(hat_pos)
        ylabel = r"$|\hat{\eta}(k,t)|$"
    elif which == "real":
        data = hat_pos.real
        ylabel = r"$\mathrm{Re}\,\hat{\eta}(k,t)$"
    elif which == "imag":
        data = hat_pos.imag
        ylabel = r"$\mathrm{Im}\,\hat{\eta}(k,t)$"
    else:
        raise ValueError(f"which 必须是 abs/real/imag，收到 {which}")

    # 横轴范围
    k_lo = 0.0 if kmin is None else kmin
    k_hi = k_pos.max() if kmax is None else kmax
    if k_lo >= k_hi:
        raise ValueError(f"k 轴范围非法：kmin={k_lo}, kmax={k_hi}")

    # 纵轴范围（只看显示窗口内的数据）
    mask = (k_pos >= k_lo) & (k_pos <= k_hi)
    if not np.any(mask):
        raise ValueError("k 轴窗口内没有数据点")
    d_win = data[:, mask]
    if log_scale:
        # log 轴要求正值；加一个小 floor 避免 log(0)
        positive = d_win[d_win > 0]
        floor = max(float(positive.min()) * 1e-3, 1e-300) if positive.size else 1e-300
        d_plot = np.maximum(d_win, floor)
        frame_lo = d_plot.min(axis=1)
        frame_hi = d_plot.max(axis=1)
        run_lo = np.minimum.accumulate(frame_lo)
        run_hi = np.maximum.accumulate(frame_hi)
        y_lo_arr = run_lo * 0.5
        y_hi_arr = run_hi * 2.0
    else:
        frame_lo = d_win.min(axis=1)
        frame_hi = d_win.max(axis=1)
        if which != "abs":
            # 实部/虚部有正负，保证 0 在范围内
            frame_lo = np.minimum(frame_lo, 0.0)
            frame_hi = np.maximum(frame_hi, 0.0)
        y_lo_arr, y_hi_arr = expanding_y_limits(frame_lo, frame_hi)

    print(f"[spectrum] y 轴逐帧扩展：初始 "
          f"[{y_lo_arr[0]:.3e}, {y_hi_arr[0]:.3e}]"
          f" -> 最终 [{y_lo_arr[-1]:.3e}, {y_hi_arr[-1]:.3e}]")

    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=dpi)
    (line,) = ax.plot([], [], lw=1.6, color="#1f77b4", label = ylabel)

    ax.set_xlim(k_lo, k_hi)
    if log_scale:
        ax.set_yscale("log")
    ax.set_ylim(y_lo_arr[0], y_hi_arr[0])
    ax.set_xlabel("k  (rad/m)")
    ax.set_ylabel(ylabel)
    ax.grid(True, ls=":", lw=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    
    # 统一留白布局，避免标题被挡
    fig.subplots_adjust(top=0.88, bottom=0.10, left=0.08, right=0.97)

    def format_info(i:int)-> str:
        if ep_series is None:
            return "$E_p$ = N/A"
        return f"$E_p$ = {ep_series[i]:.6e}"
    
    dummy = Line2D([], [], linestyle="none", marker="", color="none")
    legend = ax.legend(
        [dummy], [format_info(0)],
        loc="upper right",
        framealpha=0.9,
        handlelength=0.0,   # 去掉左侧手柄占位，文字更紧凑
        handletextpad=0.0,
    )

    def init():
        line.set_data([], [])
        legend.get_texts()[0].set_text(format_info(0))
        ax.set_title("Fourier spectrum of η")
        return (line,legend)

    def update(i: int):
        line.set_data(k_pos, data[i])
        ax.set_ylim(y_lo_arr[i], y_hi_arr[i])
        legend.get_texts()[0].set_text(format_info(i))
        ax.set_title(f"Fourier spectrum of η   t = {t[i]:.4f}   ({i+1}/{nt})")
        return (line, legend)

    ani = animation.FuncAnimation(
        fig, update, frames=nt, init_func=init,
        interval=1000.0 / fps, blit=False,
    )

    suffix = out_path.suffix.lower()
    if suffix == ".gif":
        ani.save(str(out_path), writer="pillow", fps=fps)
    elif suffix in (".mp4", ".mov", ".mkv", ".webm"):
        ani.save(str(out_path), writer="ffmpeg", fps=fps, dpi=dpi)
    else:
        raise ValueError(f"不支持的输出格式：{suffix}（请用 .mp4 或 .gif）")

    plt.close(fig)
    print(f"[OK] 已生成谱动画：{out_path}")

def build_evi_plot(
    evi_path: Path,
    out_path: Path,
    t_limit: float | None = None,
    dpi: int = 150,
):
    """
    读取 EVI.txt，绘制 E_total/Ek/Ep、I、V 随时间演化的三子图 PNG。
    t_limit 用于与其它动画共享稳定时间截断；None 时用 EVI 自己的最后时刻。
    """
    t, Ek, Ep, I_mom, V_mom = load_EVI(evi_path)

    t_end = float(t[-1])
    if t_limit is not None:
        t_end = min(t_end, float(t_limit))
    keep = t <= t_end + 1e-12 * max(1.0, abs(t_end))
    if not np.all(keep):
        t = t[keep]
        Ek = Ek[keep]
        Ep = Ep[keep]
        I_mom = I_mom[keep]
        V_mom = V_mom[keep]
    if t.size == 0:
        raise ValueError("[EVI] 没有可用的稳定时间步")

    E_total = Ek + Ep

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.0),
                             dpi=dpi, sharex=True)

    # --- 能量 ---
        # --- 能量：左轴 E_total，右轴 Ek/Ep ---
    ax0 = axes[0]
    ax0_r = ax0.twinx()

    l_total, = ax0.plot(t, E_total, color="#1f77b4", lw=2.0, label="E_total")
    l_ek,    = ax0_r.plot(t, Ek, color="#2ca02c", lw=1.2, ls="--", label="Ek")
    l_ep,    = ax0_r.plot(t, Ep, color="#ff7f0e", lw=1.2, ls="--", label="Ep")

    ax0.set_ylabel("E_total", color="#1f77b4")
    ax0_r.set_ylabel("Ek, Ep", color="#2ca02c")
    ax0.tick_params(axis="y", colors="#1f77b4")
    ax0_r.tick_params(axis="y", colors="#2ca02c")

    # 合并左右轴图例
    handles = [l_total, l_ek, l_ep]
    labels = [h.get_label() for h in handles]
    ax0.legend(handles, labels, loc="best", fontsize=9,
               framealpha=0.9, ncol=3)

    ax0.grid(True, ls=":", lw=0.6, alpha=0.6)
    ax0.set_axisbelow(True)

    # --- 动量 ---
    ax1 = axes[1]
    ax1.plot(t, I_mom, color="#d62728", lw=2.0)
    ax1.set_ylabel("I (momentum)")
    ax1.grid(True, ls=":", lw=0.6, alpha=0.6)
    ax1.set_axisbelow(True)

    # --- 体积 ---
    ax2 = axes[2]
    ax2.plot(t, V_mom, color="#9467bd", lw=2.0)
    ax2.set_ylabel("V (volume)")
    ax2.set_xlabel("t")
    ax2.grid(True, ls=":", lw=0.6, alpha=0.6)
    ax2.set_axisbelow(True)

    fig.suptitle("EVI time evolution")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"[OK] 已生成 EVI 演化图：{out_path}")

# ---------------------------------------------------------------------
# 动画主函数
# ---------------------------------------------------------------------
def build_animation(
    eta_path: Path,
    beta_path: Path,
    out_path: Path,
    fps: int = 20,
    dpi: int = 150,
    eta_scale: float = 1.0,
    beta_offset: float | None = None,
    beta_scale: float = 1.0,
    evi_path: Path | None = None,
    xmin: float | None = None,
    xmax: float | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
):
    # ---- 读 eta / beta ----
    x, t, eta = load_wide_table(eta_path)
    x_b, t_b, beta = load_wide_table(beta_path)

    if x.shape != x_b.shape or not np.allclose(x, x_b):
        raise ValueError("eta.txt 与 beta.txt 的 x 轴不一致")

    nt = min(len(t), len(t_b))
    if len(t) != len(t_b):
        warnings.warn(
            f"eta 与 beta 的有效时间步数不同（{len(t)} vs {len(t_b)}），"
            f"将取共同稳定区间的前 {nt} 个时间步"
        )
    if nt == 0:
        raise ValueError("eta 与 beta 没有共同的有效时间步")
    t = t[:nt]
    eta = eta[:nt]
    t_b = t_b[:nt]
    beta = beta[:nt]
    if not np.allclose(t, t_b):
        raise ValueError("eta.txt 与 beta.txt 时间列不一致")

    # 若同目录存在 xi.txt，也用它的有限数据段约束稳定时间范围。
    t_cap = float(t[-1])
    xi_end = _stable_end_from_xi(eta_path, x)
    if xi_end is not None:
        if xi_end < t_cap - 1e-12 * max(1.0, abs(t_cap)):
            warnings.warn(
                f"xi.txt 的最后有效时刻为 t={xi_end:.6g}，"
                f"动画将截断到该时刻"
            )
        t_cap = min(t_cap, xi_end)

    # ---- 读 EVI（可选）----
    E_total = None
    Ek = Ep = I_mom = V_mom = None
    t_lim = t_cap
    t_evi = None
    if evi_path is not None:
        t_evi, Ek, Ep, I_mom, V_mom = load_EVI(evi_path)
        if t_evi[-1] < t_lim - 1e-12 * max(1.0, abs(t_lim)):
            warnings.warn(
                f"EVI.txt 的最后有效时刻为 t={t_evi[-1]:.6g}，"
                f"动画将截断到该时刻"
            )
        t_lim = min(t_lim, float(t_evi[-1]))

    keep = t <= t_lim + 1e-12 * max(1.0, abs(t_lim))
    if not np.all(keep):
        t = t[keep]
        eta = eta[keep]
        beta = beta[keep]
    if t.size == 0:
        raise ValueError("eta/beta/EVI/xi 没有共同的有效时间区间")

    if t_evi is not None:
        if (len(t_evi) != len(t)
                or not np.allclose(t_evi, t, rtol=0, atol=1e-12)):
            warnings.warn(
                f"EVI.txt 行数({len(t_evi)})或时间列与 eta.txt 不一致，"
                "将按时间线性插值到 eta 的时间轴"
            )
            Ek    = np.interp(t, t_evi, Ek)
            Ep    = np.interp(t, t_evi, Ep)
            I_mom = np.interp(t, t_evi, I_mom)
            V_mom = np.interp(t, t_evi, V_mom)

        E_total = Ek + Ep

    nt = len(t)
    print(f"读取完成：{nt} 个时间步, {len(x)} 个空间点")
    print(f"  稳定时间范围：t ∈ [{t[0]:.6f}, {t[-1]:.6f}]")

    if E_total is not None:
        print(f"  已读 EVI.txt："
              f"Ek ∈ [{Ek.min():.6e}, {Ek.max():.6e}], "
              f"Ep ∈ [{Ep.min():.6e}, {Ep.max():.6e}], "
              f"E  ∈ [{E_total.min():.6e}, {E_total.max():.6e}], "
              f"I  ∈ [{I_mom.min():.6e}, {I_mom.max():.6e}], "
              f"V  ∈ [{V_mom.min():.6e}, {V_mom.max():.6e}]")

    # ---- β 的显示变换 ----
    if beta_offset is None:
        beta_offset = float(beta.min())
    beta_disp = (beta - beta_offset) * beta_scale

    # 用于图例/坐标轴显示的 β 基线标签（处理符号，避免出现 "β − -1"）
    if beta_offset < 0:
        beta_label = f"(β + {abs(beta_offset):.6g}) * {beta_scale:.6g}"
    elif beta_offset > 0:
        beta_label = f"(β − {beta_offset:.6g}) * {beta_scale:.6g}"
    else:
        beta_label = f"β * {beta_scale:.6g}"

    # ---- η 的显示变换 ----
    eta_disp = eta * eta_scale
    eta_label = f"η * {eta_scale:.6g}"

    print(f"  η 显示：eta_scale = {eta_scale:.6g}")
    print(f"    η_display 范围 = [{eta_disp.min():.6e}, {eta_disp.max():.6e}]")
    print(f"  β 显示：beta_offset = {beta_offset:.6g}, "
          f"beta_scale = {beta_scale:.6g}")
    print(f"    β_display 范围 = [{beta_disp.min():.6e}, {beta_disp.max():.6e}]")

    # ---- x 显示窗口 ----
    x_lo = x.min() if xmin is None else xmin
    x_hi = x.max() if xmax is None else xmax
    if x_lo >= x_hi:
        raise ValueError(f"x 轴范围非法：xmin={x_lo}, xmax={x_hi}")
    x_sel = (x >= x_lo) & (x <= x_hi)
    if not np.any(x_sel):
        raise ValueError("x 轴窗口内没有数据点")

    # ---- Y 轴范围：默认随帧逐步扩展，或使用 --ymin/--ymax 固定 ----
    if (ymin is None) != (ymax is None):
        raise ValueError("ymin 和 ymax 需要同时指定或同时省略")
    if ymin is not None:
        if ymin >= ymax:
            raise ValueError(f"y 轴范围非法：ymin={ymin}, ymax={ymax}")
        y_lo_arr = np.full(nt, float(ymin))
        y_hi_arr = np.full(nt, float(ymax))
        y_axis_note = f"固定 [{ymin:.6e}, {ymax:.6e}]"
    else:
        eta_win = eta_disp[:, x_sel]
        beta_win = beta_disp[:, x_sel]
        frame_lo = np.minimum(eta_win.min(axis=1), beta_win.min(axis=1))
        frame_hi = np.maximum(eta_win.max(axis=1), beta_win.max(axis=1))
        y_lo_arr, y_hi_arr = expanding_y_limits(frame_lo, frame_hi)
        y_axis_note = (f"逐帧扩展 [{y_lo_arr[0]:.6e}, {y_hi_arr[0]:.6e}]"
                       f" -> [{y_lo_arr[-1]:.6e}, {y_hi_arr[-1]:.6e}]")
    print(f"  y 轴：{y_axis_note}")

    # ---- 画布与单 Y 轴 ----
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=dpi)

    c_eta  = "#1f77b4"     # 蓝
    c_beta = "#d62728"     # 红

    (line_eta,)  = ax.plot([], [], color=c_eta,  lw=2.3, label=eta_label)
    (line_beta,) = ax.plot([], [], color=c_beta, lw=2.3, label=beta_label)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo_arr[0], y_hi_arr[0])

    ax.set_xlabel("x")
    if eta_scale != 1.0:
        ax.set_ylabel(f"η × {eta_scale:.3e}   /   {beta_label}")
    else:
        ax.set_ylabel(f"η   /   {beta_label}")
    ax.grid(True, ls=":", lw=0.6, alpha=0.6)
    ax.set_axisbelow(True)

    # 给顶部 info_text 和 ax.set_title 都留足空间
    fig.subplots_adjust(top=0.86, bottom=0.10, left=0.08, right=0.97)

    # ---- 图例标题：仅保留 EVI（能量/动量/体积），时间移到全局标题 ----
    def format_legend_info(k: int) -> str:
        if E_total is None:
            return ""  # 没有 EVI 数据时，图例不需要额外标题
        return (f"E  = {E_total[k]:.6e}\n"
                f"Ek = {Ek[k]:.6e}\n"
                f"Ep = {Ep[k]:.6e}\n"
                f"I  = {I_mom[k]:.6e}\n"
                f"V  = {V_mom[k]:.6e}")

    legend_title0 = format_legend_info(0)

    # 如果 legend_title0 为空，Matplotlib 不会显示 title 区域，排版更紧凑
    legend = ax.legend(
        [line_eta, line_beta], [eta_label, beta_label],
        loc="upper right",
        framealpha=0.9,
        title=legend_title0,
        title_fontsize=9,
    )

    # ---- 帧回调 ----
    def init():
        line_eta.set_data([], [])
        line_beta.set_data([], [])
        legend.set_title(format_legend_info(0))
        ax.set_title("Wave / Bathymetry evolution")
        return line_eta, line_beta, legend

    def update(k: int):
        line_eta.set_data(x, eta_disp[k])
        line_beta.set_data(x, beta_disp[k])
        ax.set_ylim(y_lo_arr[k], y_hi_arr[k])
        
        # 1. EVI 信息留给图例
        legend.set_title(format_legend_info(k))
        
        # 2. 时间 t 放到上方总标题后面
        ax.set_title(f"Wave / Bathymetry evolution   t = {t[k]:.4f}   ({k+1}/{nt})")
        
        return line_eta, line_beta, legend

    ani = animation.FuncAnimation(
        fig, update,
        frames=nt,
        init_func=init,
        interval=1000.0 / fps,
        blit=False,
    )

    # ---- 保存 ----
    suffix = out_path.suffix.lower()
    if suffix == ".gif":
        ani.save(str(out_path), writer="pillow", fps=fps)
    elif suffix in (".mp4", ".mov", ".mkv", ".webm"):
        ani.save(str(out_path), writer="ffmpeg", fps=fps, dpi=dpi)
    else:
        raise ValueError(f"不支持的输出格式：{suffix}（请用 .mp4 或 .gif）")

    plt.close(fig)
    print(f"[OK] 已生成：{out_path}")
    return float(t[-1])


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="根据 DNO 输出文件生成 η–x 与 β–x 的演化动画（单 Y 轴，"
                    "可选叠加 EVI 能量/动量/体积显示）",
        epilog="稳定区间：逐行读取，遇到 NaN/Inf 或格式异常即停止；"
               "eta/beta/EVI 取共同稳定区间。若 eta 同目录存在 xi.txt，"
               "也会用其有限数据段约束动画范围（xi 不绘图）。"
    )
    ap.add_argument("--eta",  default="results/eta.txt",
                    help="η 数据文件（默认 results/eta.txt）")
    ap.add_argument("--beta", default="results/beta.txt",
                    help="β 数据文件（默认 results/beta.txt）")
    ap.add_argument("--evi",  default="results/EVI.txt",
                    help="EVI 数据文件（默认 results/EVI.txt；传 '' 表示禁用）")
    ap.add_argument("--out",  default="results/eta_beta_animation.mp4",
                    help="输出文件名；后缀决定格式（.mp4 / .gif）")
    ap.add_argument("--fps",  type=int, default=20,
                    help="帧率，默认 20")
    ap.add_argument("--dpi",  type=int, default=150,
                    help="渲染 dpi，默认 150")
    ap.add_argument("--eta-scale", type=float, default=1.0,
                    help="η 的显示缩放因子（仅用于可视化）。默认 1.0。")
    ap.add_argument("--beta-offset", type=float, default=None,
                    help="β 的显示基线（减法项）。默认取 β 的最小值。")
    ap.add_argument("--beta-scale", type=float, default=1.0,
                    help="β 的显示缩放因子。默认 1.0。")
    ap.add_argument("--xmin", type=float, default=None,
                    help="x 轴显示下限（默认取数据最小值）")
    ap.add_argument("--xmax", type=float, default=None,
                    help="x 轴显示上限（默认取数据最大值）")
    ap.add_argument("--ymin", type=float, default=None,
                    help="表面动画 y 轴下限；需与 --ymax 同时指定，默认逐帧自动扩展")
    ap.add_argument("--ymax", type=float, default=None,
                    help="表面动画 y 轴上限；需与 --ymin 同时指定，默认逐帧自动扩展")
    ap.add_argument("--mode", choices=["surface", "spectrum", "both"],
                    default="surface",
                    help="画什么：surface=η–x 动画；spectrum=η̂(k) 动画；both=两者都画")
    ap.add_argument("--spectrum-out", default="results/eta_spectrum.mp4",
                    help="谱动画输出文件名（默认 results/eta_spectrum.mp4）")
    ap.add_argument("--which", choices=["abs", "real", "imag"], default="abs",
                    help="谱动画画 |η̂| / Re η̂ / Im η̂（默认 abs）")
    ap.add_argument("--kmin", type=float, default=None,
                    help="谱动画 k 轴下限 (rad/m)，默认 0")
    ap.add_argument("--kmax", type=float, default=None,
                    help="谱动画 k 轴上限 (rad/m)，默认 k 的最大值")
    ap.add_argument("--log-scale", action="store_true",
                    help="谱动画纵轴用对数刻度")
    ap.add_argument("--evi-png", default="results/EVI_evolution.png",
                    help="EVI 物理量随时间演化的 PNG；传 '' 禁用")
    args = ap.parse_args()

    if (args.ymin is None) != (args.ymax is None):
        ap.error("--ymin 和 --ymax 需要同时指定或同时省略")
    if args.ymin is not None and args.ymin >= args.ymax:
        ap.error("--ymin 必须小于 --ymax")

    # 解析 EVI 文件（可选）
    evi: Path | None = None
    if args.evi:                      # 空字符串 → 禁用
        p = Path(args.evi)
        if p.exists():
            evi = p
        else:
            print(f"[warn] 未找到 {p}，将不显示能量信息")
            evi = None

    stable_end = None
    if args.mode in ("surface", "both"):
        stable_end = build_animation(
            Path(args.eta), Path(args.beta), Path(args.out),
            fps=args.fps, dpi=args.dpi,
            eta_scale=args.eta_scale,
            beta_offset=args.beta_offset,
            beta_scale=args.beta_scale,
            evi_path=evi,
            xmin=args.xmin, xmax=args.xmax,
            ymin=args.ymin, ymax=args.ymax,
        )
    if args.mode in ("spectrum", "both"):
        build_spectrum_animation(
            Path(args.eta), Path(args.spectrum_out),
            fps=args.fps, dpi=args.dpi,
            kmin=args.kmin, kmax=args.kmax,
            log_scale=args.log_scale,
            which=args.which,
            t_limit=stable_end,
        )
    # 独立的 EVI 演化 PNG（与 --mode 无关，只要 EVI 文件可用就生成）
    if args.evi_png and evi is not None:
        build_evi_plot(
            evi, Path(args.evi_png),
            t_limit=stable_end,
            dpi=args.dpi,
        )


if __name__ == "__main__":
    main()