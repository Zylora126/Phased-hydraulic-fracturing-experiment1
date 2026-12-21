# 二维相场压裂：固定应力权重实验

本目录按一次求解一个进程来调度。JSON 配置递归覆盖，某个组合失败不中断
后面的组合。这里不包含自适应网格、自适应步长和夹杂算例。V1 的无裂缝固结、
V2 的 Mandel、V3 的预制缝、V4 的 Sneddon 缝宽、V4b 的注水 Sneddon 和 V5 的 KGD 扩展已经实现。

## 环境

V1 和 V2 需要 FEniCSx 0.10（`dolfinx`）和 PETSc。本机的求解器在
Ubuntu 里，不在 Windows 的 Python 里。`--dry-run`、配置校验、解析解测试
和 `postprocess.py` 不导入 `dolfinx`。未知的 `case` 仍会抛出 `NotImplementedError`。

在 Ubuntu 中进入本目录后运行：

```bash
python3 tests/test_config.py
python3 tests/test_terzaghi.py
python3 tests/test_mandel.py
python3 tests/test_weights.py
python3 tests/test_kgd.py
python3 tests/test_axes.py
python3 run_v1.py --dry-run
python3 run_v2.py --dry-run
python3 run_v3.py --dry-run
```

V1 是无裂缝固结，三种耦合，权重固定为 `L0`。柱长 15 m、排水端压应力
2 MPa 来自 You–Yoshioka 2023 预印本第 4.1 节。横向高度 1 m 只用来约束
侧向位移。时间步与预印本一样取 `dt = 1 s`，算到 400 s。
改时间步或网格就改 `configs/v1_consolidation.json`。

V2 是无裂缝 Mandel 问题，三种耦合，权重仍固定为 `L0`。试样取
四分之一 `[0, 1] × [0, 1]` m，半板上的压力 `F = 2e6` N/m。刚性压板的
沉降用解析解作为 `y = b` 的 Dirichlet 条件，侧边 `x = a` 排水且无面力。
`dt = 0.02` s，算到 2 s。几何和步长在 `configs/v2_mandel.json`。
每个任务另写 `history.csv`，里面有中心压力和压板反力。反力应接近 `-F`。

V3 是预制缝，只跑迭代的固定应力，八个权重各做固结和注水。
几何按 ARMA 25-498 图 1 和图 4：宽 30 m、高 15 m，水平缝长 6 m 并位于中心。
固结底边固定，顶边 `p = 0` 且受 2 MPa 压力。注水四边辊轴、四边 `p = 0`，
`Q = 0.1 m²/s`，初始缝宽 `0.001 m`，`G_c = 1e12` 用来阻止扩展。
缝核一层单元的节点取 `v = 0`，积分点上 `g = 0`；`mechanics_floor = 1e-4`
只进力学刚度，不进 `L_loc`。`dt = 1 s`、100 步与图的步数相同，Δt、`ℓ` 和
单元尺寸正文没有给出。储存模量取常数 `M = 1/(φ c_f)`。达到迭代上限 300
时记录并继续，不把复现出来的顶满当成任务失败。扫描线是过中心的竖直线，
`x` 从顶边向下量。`--kappa` 只跑求解轴的 κ 扫描：`Lkappa` 四档和 `Lstar`，
两个场景共 10 个任务，写入新的 `run_id`。

V4 是第 4.3 节的静止 Sneddon 缝。图 7 的域是 90 m×60 m，四边辊轴，中心缝长
2.2 m。`E = 1.7e10 Pa`、`ν = 0.2`、`α_m = 0`、`φ = 0`，压力 `1e5 Pa` 只加在
`v = 0` 的缝核节点上，不求解流动。相场停在初始缝上。每个权重解一次力学，
`n_iter` 记为 1。`L0` 和 `Lloc` 的动量系数相同。有效半长用式 (68)，`c_n`
用本模型 `n = 2` 的 `1/2`，不是他们作图用的 AT1。`h = 0.1 m` 再加密到
`0.05 m`，`ℓ/h` 取 4、2、1。加密网格是 1800×1200，`--max-runs 24` 只跑粗网格。
这台机器内存放不下该网格的内存分解，加密档改用 MUMPS 外存分解，因子写到 `/tmp/v4-mumps`。

V4b 是注水版 Sneddon，配置在 `configs/v4b_sneddon_injection.json`。几何、材料、
注入和网格都与 V5 相同，只把 `G_c` 取成 `1e12` 阻止扩展，算到 0.5 s（14 步，破裂前）。
缝口压力对照体积平衡解 `p = Q t E'/(2π a_eff²)`。开度剖面给两个误差：
`opening_shape_l2` 用数值缝口压力的 Sneddon 椭圆，只看形状；`opening_balance_l2`
用体积平衡压力，滤失和缝尖外的体积都算进去。同一次计算同时给出迭代次数和缝宽，
论文主图由 V4b 画。`run_v4b.py` 跑 `L0`、`Lloc`、`Lkappa` 四档、`Lstar` 和 `Lk`
的 `k = 1e-2, 1e-3`，共 9 个任务。

V4b 和 V5 有两处偏离 You–Yoshioka 2023，都写在配置的 `source` 里。
`initial_aperture = 1e-4 m` 只进渗透率，不进力学和缝体积；不加时缝宽为 0 的缝核
没有导流能力，流体只能挤进缝口几个单元。`alpha_closure = false` 关掉 `α` 的闭合判据；
`α_m = 0` 时这个判据让两排软缝核的中线节点只拉伸一排，储流量只计这一排，
缝口压力和开度都只有体积平衡值的约 1%。

V5 是第 4.4 节的韧性主导 KGD，半模型 45 m×120 m，初始缝长 2 m，缝口注入
`Q/2`。`E = 17e9 Pa`、`ν = 0.2`、`α_m = 0`、`φ = 0`、`c_f = 0`、
`μ = 1e-8 Pa·s`、`G_c = 300 N/m`、`ξ = 10`。`Km = 1e-18 m²`，
与图 12–14(a) 的网格对照相同。`1e-19 m²` 的两步筛选已经出现零主元和迭代振荡。
配置里仍是文献步长：前 10 步 `Δt = 0.01 s`，之后 `Δt = 0.1 s`，横轴到 10 s。
网格是带状加密：粗网格 56×150（`h ≈ 0.8 m`），在 `x ≤ 16 m`、`|y - 60| ≤ 2 m`
的带内加密 3 次到 `h = 0.1 m`（`a0/h = 20`、`ℓ/h = 4`），约 3.1 万个单元。
权重由 V4b 决定：每步都在迭代上限内收敛、且 `opening_shape_l2 ≤ 0.1` 的才进 V5。
`python3 run_v5.py` 把这些权重各算到 0.5 s（破裂前），每 10 次迭代打印残差。
`python3 run_v5.py --propagate` 算到 2 s，越过约 0.8 s 的破裂。
`python3 run_v5.py --full` 按配置算到 10 s，共 109 步。
`history.csv` 另有破裂前的参照列 `pressure_sneddon`、`opening_sneddon` 和每步墙钟 `wall_s`。
`solver.freeze_in_step` 打开后，渗透率里的缝宽和 `α` 的张开判据改用上一时间步的位移，默认关闭。
解析半长从 0 起算，网格上的初始缝是 2 m。
`steps.csv` 里的压力和开度列在 V5 是缝口值相对解析解的误差，时间曲线在 `history.csv`。

V3–V5 的力学矩阵只在相场更新后组装和分解一次（`solver/linear.py`），
同一相场下的固定应力迭代只重组右端项。压力矩阵依赖上一次位移，每次迭代仍重组。
`solver.reuse_mechanics = false` 退回每次重组，用来核对。

## 对照轴

材料参数放在 `configs/base.json`，不随权重或耦合改变。V1 的柱长和载荷
在 `configs/v1_consolidation.json`。V3 的几何在 `configs/v3_prefracture.json`。
V4 的材料和几何在 `configs/v4_sneddon.json`，不用表 1 的 `E = 3e8 Pa`。
V5 的材料和几何在 `configs/v5_kgd.json`，用的是第 4.4 节表 3，不是表 1。

- `weight` 分两条轴。
  - 求解轴只改压力方程的稳定项，动量方程相同：`L0`、`Lloc`、`Lkappa`（`kappa = 1e-1, 1e-2, 1e-3, 1e-4`，
    权重 `α²/(max(g, κ) K_dr)`）、`Lstar`（`κ* = E' h_e/(4 a K_dr)`，V5 每步按式 (70) 的缝长更新）。
    `κ = 1` 回到 `L0`，`κ → 0` 回到 `Lloc`。`κ*` 是量级估计，不是收敛定理。
  - 本构轴改动量方程，只用缝宽评判：`Lk`（`k = 1e-1, 1e-2, 1e-3, 1e-4`）、`Lmatch`（`b = 0, 1`）。
- `coupling`：只在 V1、V2 比较 `one_pass`、`fixed_stress`、`monolithic`。没有 fixed-strain。V2 也只跑这三种，权重固定为 `L0`。

平面应变的约化模量记为 `K_dr = lambda+mu`。相场约定 `v = 1` 完好，不可逆用历史场。
三个场都是 P1，时间离散是向后 Euler。压力和位移的相对容差是 `1e-6`，迭代上限 `300`。

## 运行顺序

V1 的固结不过关，不跑 V3。Sneddon 缝宽不过关，不跑 V5。V4b 没有合格的权重，不跑 V5。

```bash
python3 run_v1.py --dry-run
python3 run_v2.py --dry-run
python3 run_v3.py --dry-run
python3 run_v3.py --kappa --dry-run
python3 run_v4.py --dry-run
python3 run_v4b.py --dry-run
python3 run_v5.py --dry-run
python3 run_v5.py --propagate --dry-run
python3 run_v5.py --full --dry-run
```

`run_v1.py` 在无裂缝固结上跑三种耦合，权重固定为 `L0`。
`run_v2.py` 在 Mandel 上跑同样的三种耦合。
`run_v3.py` 在预制缝固结和注水上各跑八个权重，耦合保持迭代的固定应力。
`run_v4.py` 跑八个权重、三档 `ℓ/h` 和两次网格，共 48 个任务。
`run_v4b.py` 跑 9 个权重的注水 Sneddon。
`run_v5.py` 默认把 V4b 合格的权重算到破裂前，`--propagate` 算到 2 s，`--full` 算到 10 s。
`history.csv` 里有缝口压力、开度和半长，以及对应的解析值。

已完成且记在 `results/summary.csv` 里的 `run_id` 会跳过。重算时加 `--force`。
每个任务的有效配置写到 `results/<study>/<run_id>/effective_config.json`。

## 结果表

`steps.csv` 的列是：

`step, time, n_iter, pressure_l2, aperture_u_plus_l2, aperture_opening_l2`

`aperture_u_plus_l2` 是单侧法向位移相对 `u+` 的误差。
`aperture_opening_l2` 是上下表面位移差相对 `2u+` 的误差。两列不要相加。

```bash
python postprocess.py
```

它把已有 `steps.csv` 的末步填回 `results/summary.csv`，不删除调度记录。
`plot_results.plot_iteration_vs_aperture` 等 V4 有曲线后再实现。
