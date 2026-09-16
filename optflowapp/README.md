# optflowapp — 光学模型 / DDM 边库文件生成器

`optflowapp` 是一个独立的包（与 `litho` 并列），用 Jinja2 模版生成 DUV OPC 流程所需的
三种文本文件，并提供一个 Textual 终端界面来配置参数：

| 模版 | 生成文件 | 说明 |
| --- | --- | --- |
| `templates/optical_duv.opt.j2` | `Optical` | 薄掩模光学参数文件（Hopkins / SOCS，无 M3D） |
| `templates/optical_duv_m3d.opt.j2` | `Optical_m3d` | 继承上一模版，追加 `hha 1` / `ddm_model full` / `hha_sectorization` 段 |
| `templates/ddm_library.in.j2` | `ddm_library.in` | `masksim` 的 `make_ddm_edge_library` 输入（真正的 "M3D 文件"），其 `illumination` 指向 `Optical_m3d` |

所有关键字、参数顺序和单位都逐条对照手册的 *Optical File Parameters* 参考章节和
*3D Mask Modeling With DDM and HHA* 附录；每个字段的 `Usage` 行原样保存在
`optflowapp/schema.py` 里并显示在 TUI 的悬浮提示中。EUV 专用关键字
（`pupilObscuration`、`tatian*`、`zernike_rms_flag`、`euv_multilayer`、`ddm_model approx` …）
不会出现。

## 手册对照要点

- `substrate N K`：光学文件里的衬底是可选的 Z 轴关键字（手册仅在矢量/薄膜标量模型时需要），
  只有 **两个** 参数，不写注释字串；N、K 同时留空则整行省略。DDM 输入里的
  `substrate n [phasedepth] [underetch] [slope] [rounding]` 则是另一套语法。
- `imagediffusion` 双高斯形式是 `weight1 w1 sigma1 s1 weight2 w2 sigma2 s2`。
- `zernike {file | inline} x_location loc`：`x_location` 为必填。
- COMPOSITE 原语的 profile 只有 `SHARP | ERF | MAP`；`QUAD / DIPOLE / OFFAXIS` 原语用
  `sigma_cntr rotangle radius` 参数化，`SQUARE / AUTOMAP / COHERENT` 没有 profile。
- **Profile 与平滑参数**（对应 GUI "Add Source Element" 对话框，手册 Table 6-5，建议值 ERF）：
  `illumination.profile = ERF | SHARP | MAP`。ERF 时按形状要求 `dsigma`（外沿）、`dsigma_in`
  （有 sigma_in 的形状）、`dillumangle`（QUASAR / ASML_*），写在形状参数之后：
  `ANNULAR ERF weight 1 sigma 0.9 sigma_in 0.7 dsigma 0.05 dsigma_in 0.05 ...`；
  CROSS_QUAD 没有 delta。MAP 需要 `map_file`（`FILE map_file`）。只有 COMPOSITE 原语带
  profile，所以 ERF / MAP（或任何极化）会把简单 `illumtype` 转成单原语 COMPOSITE；
  `SHARP` 且无极化时保持 `illumtype ANNULAR` + `opticalsystem ... sigma sigma_in` 形式。
- **光源极化只能写在 COMPOSITE 原语行末尾**（`UNPOLARIZED | TE | TM | LINEARX | LINEARY |
  LINEAR w direction | ASML_QUADRANT | SPLIT_XY`，每行最多 3 项，权重 (0, 1]，权重和不为 1
  时给出警告）。TUI 中与 GUI 一致：勾选类型 + 填权重（LINEAR 另填方向角）。
  `illumination.polarization` 非空时，渲染器会把简单 `illumtype`（STANDARD / ANNULAR /
  QUASAR / CROSS_QUAD / ASML_*）自动转成单原语 COMPOSITE；QUAD / DIPOLE / OFFAXIS 需要
  手写 COMPOSITE。HHA/DDM 只接受 UNPOLARIZED / TE / TM / LINEARX / LINEARY / SPLIT_XY。
- `hha_sector`：给了 `sigma_in / illumangle / rotangle` 中任意一个就必须三个都给。
- `crosstalk_range auto` 与 `crosstalk_stepsize` 互斥；`corner_type chopped/rounded` 必须有 `corner_range`。

## 22 nm 平面工艺默认值（来源见 `model.MATERIALS_193`）

| 项 | 默认值 | 依据 |
| --- | --- | --- |
| 曝光 | 193 nm, NA 1.35, 水 1.43664 | 手册 `ambient` 示例（193.39 nm, 21.5 ℃） |
| 光源 | 环形 σ 0.9 / 0.7, ERF dsigma 0.05 / dsigma_in 0.05, `SPLIT_XY 1`（XY 极化） | 1.35 NA 金属层 L/S 的标准 OAI 设置；极化对致密图形对比度的提升见 RIT / IBM 文献 |
| 晶圆膜层 | 100 nm 抗蚀剂 (1.71, 0.04) / 35 nm BARC (1.82, 0.34) / Si (0.883, 2.778) | 22 nm SRAM SMO 实验所用胶+BARC 厚度；TOK 193 胶 1.71/0.039；Brewer 193 BARC 1.82/0.34；Si Aspnes |
| 掩模 (预设 `attpsm_mosi_6pct`) | 石英 1.5607 + MoSi 68 nm (2.422, 0.586) | RCWA 掩模建模常用值 |
| 掩模 (预设 `binary_cr_cro`) | Cr 55 nm (1.477, 1.762) + CrO 18 nm (1.965, 1.201) | 同上 |
| DDM | gridsize 0.002, stackslope 86, crosstalk all + range auto | 手册推荐 |

## PSM 类型与 `phasedepth` / 薄掩模层声明

| 掩模类型 | 相移来源 | DDM 输入 | OPC / 仿真侧的掩模层声明（手册 p.495–497） |
| --- | --- | --- | --- |
| 二元 Cr/CrO | 无 | `film` ×2，`phasedepth` 留空 | `background dark` / `clear` |
| att-PSM MoSi 6%（默认预设） | 吸收膜本身：68 nm MoSi 给出 ≈180.4° 相移、≈6% 透过 | `film 0.068 2.422 0.586`，`phasedepth` 留空；有掩模厂量测时只填石英过刻蚀补偿量（几度） | `background attenuated 0.06` + `layer VIA opc clear`，或 `background clear` + `layer poly opc atten 0.06`（透过率取 −√0.06，负号即 180°） |
| alt-PSM | 石英刻蚀井 \(d = \lambda / 2(n-1) \approx 172\) nm | `film`（Cr）+ `substrate n phasedepth 180 [underetch] [slope] [rounding]` | `layer ... phase180` |
| 无铬 CPL / 相位边 | 石英刻蚀井 | 无 `film`，`substrate n phasedepth 180 ...` | `layer ... phase180` |

要点：

- DDM 库对整叠膜解 Maxwell 方程，att-PSM 的相移与衰减由 t / n / k 自动得出；再给
  `phasedepth 180` 会把相位算两遍（变成 360°，等于二元掩模）。同理手册警告
  "Do not use an attenuated background with a phase180 layer"。
- 193 nm 石英每 1 nm 深度 ≈ 1.05°。真实 EAPSM 的 MoSi 刻蚀对石英没有停止层，开口处常有几
  nm 过刻蚀；掩模厂用膜厚 + 少量石英刻蚀凑到总相位 180°。若拿到量测值（例如膜 174° +
  石英 6°），写 `phasedepth 6`。
- MoSi 的 n、k、厚度随供应商配方变化（不少 blank 是 MoSiON/MoSi 双层），有数据时用两行
  `film` 与实测 n、k 替换预设值；`stackslope 86` 不要省。
- DDM 库只管边缘的 3D 修正，掩模是不是 att-PSM 还必须在 OPC / 仿真的层定义里声明
  （上表最后一列），这不在 Optical 或 DDM 文件中。

## Python API

```python
from optflowapp import model

model.render_optical()                                   # 22 nm 默认薄掩模文件
model.render_optical({"illumination": {"profile": "SHARP", "polarization": []}})  # 非极化 SHARP -> 保持 illumtype ANNULAR
model.render_optical({"illumination": {"polarization": [["TE", 1]]}}, m3d=True)
model.render_ddm(preset="binary_cr_cro")
model.write_m3d_set("optflowapp_out", {...}, {...})      # Optical_m3d + ddm_library.in
```

覆盖树中未知的键会被 `ParamError("unknown parameter(s): ...")` 拒绝；
`validate_optical` / `validate_ddm` 返回警告列表、对硬错误抛 `ParamError`。

## 命令行

```bash
python -m optflowapp defaults optical > opt.yaml
python -m optflowapp optical -c opt.yaml -o optflowapp_out/Optical
python -m optflowapp optical --m3d -c opt.yaml -o optflowapp_out/Optical_m3d
python -m optflowapp ddm --preset binary_cr_cro -o optflowapp_out/ddm_library.in
python -m optflowapp m3d-set optflowapp_out
python -m optflowapp tui --outdir optflowapp_out
```

## Textual TUI

`python -m optflowapp tui`（界面全英文）：

- 三个表单页：Optical file / M3D block (HHA) / DDM library input，每行一个关键字
  （紧凑单行输入，分区标题显示关键字数与必填数）；右侧 Status 卡片 + 两页实时预览
  （Optical / DDM input）。
- 手册标注的必填项：加粗标签 + 彩色竖条 + 输入底色，留空时变红并拒绝保存（`Ctrl+S`），
  保存时自动跳到第一个问题字段；状态栏显示 `required n/m filled`。
- `Ctrl+T` 在 tokyo-night / nord / catppuccin / gruvbox / textual-dark 主题间切换。
- 性能：Jinja 环境与编译后的模板缓存复用（一次渲染 ≈ 0.2 ms）；隐藏的 M3D / DDM 页用
  Textual `Lazy` 在首帧之后再挂载，窗口约 0.2 s 出现（原 0.9 s），未挂载的行由初值应答；
  预览去抖 0.2 s。
- 条件必填：`sigma_in` 只对环形/极类光源必填，QUASAR / ASML_* 需要 `illumangle`，
  COMPOSITE 需要原语行，`corner_range` 只在 chopped / rounded 时必填。
- 悬浮提示 = `Usage` 行 + 手册摘要 + 当前默认值 + 页码。
- `Filter` 框（`Ctrl+F`）按关键字过滤表单；`Required only`（`F2`）只显示必填项。
- `Mask preset` 下拉切换 6% att-PSM / 二元 Cr 掩模叠层。
- **预览可手动修改**：直接在右侧 Optical / DDM 预览里编辑文本，页签变为 “(edited)”，
  之后表单改动不再覆盖它，保存时按所见文本原样写出（并记入 `optflow_config.yaml` 的
  `manual_optical` / `manual_ddm`，下次 `--config` 载入时恢复）；`Regenerate`（`Ctrl+G`）
  丢弃手工修改、重新由表单生成。
- 保存输出 `Optical`（或 `Optical_m3d` + `ddm_library.in`）以及 `optflow_config.yaml`，
  后者可用 `--config` 重新载入。

## 测试

```bash
python3.11 -m pytest -q optflowapp/tests      # model / schema / headless Textual pilot
```

测试与包放在一起（`optflowapp/tests/`），打包时通过 `setup.py` 的 `find_packages(exclude=...)`
排除；`optflowapp_out/`（生成的模型文件）不受版本管理。本文档随包放在 `optflowapp/README.md`，
`docs/optflowapp.md` 是指向它的符号链接，供 Sphinx 文档树引用。
