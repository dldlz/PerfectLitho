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
