"""OPC test key 版图生成器 (KLayout API, 输出 OASIS)

面向 193i 浸没式光刻 (NA 1.35) 单次曝光的先进制程尺度:
理论极限 pitch = wavelength / NA / 2 ~ 71.5 nm, 工程上单次曝光
最小 pitch ~90 nm (k1 ~ 0.31), 最小 CD ~45 nm. 本模块所有结构
围绕该尺度参数化, 覆盖 OPC 模型标定 / 验证常用的图形类别:

  1D (全部区分 V=竖直线 / H=水平线 两个方向, 用于偏振/像散敏感性):
    LS_P*_V/H    线/空 pitch sweep (固定 CD, 密集到孤立)
    CD_*_V/H     CD linearity (固定占空比 1:1, 扫 CD)
    SP_*_V/H     孤立空/沟槽 (大版图上开细缝, 反色调结构)
  线端 (V/H 两方向):
    T2T_G*       头对头 tip-to-tip gap sweep (OPC 线端收缩最难结构)
    T2L_G*       头对线 tip-to-line gap sweep
  2D:
    ELBOW        嵌套 L 型转角 (corner rounding)
    COMB         梳齿交错 (interdigitated comb, 头对线阵列)
    SERP         蛇形线 (serpentine)
    CT_P*        contact 阵列 pitch sweep + 交错阵列 + 孤立孔 + 长条 via
  SRAM:
    SRAM_6T      风格化 6T 单元 (active / poly / contact 三层) 及镜像阵列
  DRAM:
    DRAM_6F2     6F^2 埋入式字线阵列 (active brick + WL + BL contact)
    DRAM_HEX     蜂窝 (六方) 电容接触孔阵列

运行方式 (在项目根目录):

    python -m litho.testkey          # 生成 output/testkey/opc_testkey.oas (+.gds)

生成后可用 Mask 直接读取 (KLayout 自动识别 OAS/GDS 格式):

    from litho.mask import Mask
    m = Mask()
    m.x_gridsize = m.y_gridsize = 2.5
    m.openGDS("output/testkey/opc_testkey.oas", layername=2, cell="LS_P090_CD45")

层号约定: 1 = active, 2 = poly/线条主层, 3 = contact,
          10 = block (每类 testkey 的范围框), 63 = 文字说明 (多边形字体)
"""

import math
import os

import klayout.db as kdb

# ---------------- 工艺尺度参数 (nm) ----------------
F = 45          # 最小半 pitch (193i 单次曝光)
CD = 45         # 最小线宽
LINE_LEN = 2000  # 1D 线条长度
N_LINES = 9     # 每组线条数

L_ACTIVE, L_POLY, L_CONTACT, L_BLOCK, L_TEXT = 1, 2, 3, 10, 63


class TestKey:
    """OPC test key 版图构建器, 所有坐标为整数 nm (dbu = 1 nm)

    说明文字用 KLayout TextGenerator 生成多边形字体, 真实画进版图
    (L_TEXT 层); 每一类 testkey (每一行) 的范围外画一个 block 层
    矩形框 (L_BLOCK 层), 方便按类别定位与切窗口
    """

    def __init__(self, topname="OPC_TESTKEY"):
        self.ly = kdb.Layout()
        self.ly.dbu = 0.001  # 1 nm
        self.top = self.ly.create_cell(topname)
        self._row_y = 0      # 当前放置行的 y 游标
        self._row_h = 0
        self._x = 0
        self.margin = 2000   # 结构间距 (nm)
        self._row_bbox = None  # 当前行累计外框 (用于 block 层)
        self._textgen = kdb.TextGenerator.default_generator()

    def layer(self, num):
        return self.ly.layer(num, 0)

    def cell(self, name):
        return self.ly.create_cell(name)

    # ---------------- 放置与标注 ----------------
    def _text(self, string, x, y, height=1000):
        """多边形字体文字, 左下角对齐到 (x, y), 返回外框"""
        region = self._textgen.text(string, self.ly.dbu)
        b = region.bbox()
        mag = float(height) / b.height()
        region = region.transformed(
            kdb.ICplxTrans(mag, 0.0, False, x - int(mag * b.left),
                           y - int(mag * b.bottom))
        )
        self.top.shapes(self.layer(L_TEXT)).insert(region)
        return region.bbox()

    def _close_row(self):
        """结束当前行: 在类别范围外画 block 层矩形框"""
        if self._row_bbox is not None and not self._row_bbox.empty():
            b = self._row_bbox.enlarged(self.margin // 2, self.margin // 2)
            self.top.shapes(self.layer(L_BLOCK)).insert(b)
            self._row_bbox = None

    def new_row(self, label):
        """开一行新的放置区, 行底部画多边形文字说明"""
        self._close_row()
        self._row_y += self._row_h + 3 * self.margin
        self._row_h = 0
        self._x = 0
        tb = self._text(label, 0, self._row_y, height=1200)
        self._row_bbox = tb
        # 结构区从说明文字上方开始 (留出结构小标注的空间)
        self._row_y = tb.top + 1800

    def place(self, cell, label=None):
        """把 cell 放进当前行, 自动排布"""
        bbox = cell.bbox()
        trans = kdb.Trans(self._x - bbox.left, self._row_y - bbox.bottom)
        self.top.insert(kdb.CellInstArray(cell.cell_index(), trans))
        placed = bbox.transformed(trans)
        self._row_bbox = placed if self._row_bbox is None \
            else self._row_bbox + placed
        width = bbox.width()
        if label:
            tb = self._text(label, self._x, self._row_y - 1400, height=600)
            self._row_bbox += tb
            width = max(width, tb.width())  # 标注比结构宽时按标注步进
        self._x += width + self.margin
        self._row_h = max(self._row_h, bbox.height())
        return cell

    # ---------------- 1D 结构 (V=竖直线, H=水平线) ----------------
    @staticmethod
    def _box(shapes, x1, y1, x2, y2, horizontal=False):
        """插入矩形; horizontal=True 时交换 x/y, 即整个图形旋转 90 度"""
        if horizontal:
            shapes.insert(kdb.Box(y1, x1, y2, x2))
        else:
            shapes.insert(kdb.Box(x1, y1, x2, y2))

    def line_space(self, cd, pitch, n=N_LINES, length=LINE_LEN, layer=L_POLY,
                   horizontal=False, name=None):
        """线/空阵列, 默认竖直线 (_V), horizontal=True 为水平线 (_H)"""
        suffix = "H" if horizontal else "V"
        c = self.cell(name or "LS_P%03d_CD%d_%s" % (pitch, cd, suffix))
        lay = c.shapes(self.layer(layer))
        for i in range(n):
            x = i * pitch
            self._box(lay, x, 0, x + cd, length, horizontal)
        return c

    def iso_space(self, cd, pad=1500, length=LINE_LEN, layer=L_POLY,
                  horizontal=False):
        """孤立空/沟槽: 两块大版图夹一条宽 cd 的细缝 (反色调结构)"""
        suffix = "H" if horizontal else "V"
        c = self.cell("SP_%03d_%s" % (cd, suffix))
        lay = c.shapes(self.layer(layer))
        self._box(lay, -pad, 0, 0, length, horizontal)
        self._box(lay, cd, 0, cd + pad, length, horizontal)
        return c

    # ---------------- 线端结构 (V/H 两方向) ----------------
    def tip_to_tip(self, cd, gap, pitch, n=N_LINES, length=LINE_LEN,
                   layer=L_POLY, horizontal=False):
        """头对头 (tip-to-tip): 同轴两段线端相对, OPC 线端收缩最难结构"""
        suffix = "H" if horizontal else "V"
        c = self.cell("T2T_G%03d_CD%d_%s" % (gap, cd, suffix))
        lay = c.shapes(self.layer(layer))
        half = (length - gap) // 2
        for i in range(n):
            x = i * pitch
            self._box(lay, x, 0, x + cd, half, horizontal)
            self._box(lay, x, half + gap, x + cd, length, horizontal)
        return c

    def tip_to_line(self, cd, gap, pitch, n=N_LINES, length=LINE_LEN,
                    layer=L_POLY, horizontal=False):
        """头对线 (tip-to-line): 一排线端垂直逼近一条长横线"""
        suffix = "H" if horizontal else "V"
        c = self.cell("T2L_G%03d_CD%d_%s" % (gap, cd, suffix))
        lay = c.shapes(self.layer(layer))
        width_total = (n - 1) * pitch + cd
        # 底部长线 (与线条方向垂直)
        self._box(lay, -cd, -gap - cd, width_total + cd, -gap, horizontal)
        for i in range(n):
            x = i * pitch
            self._box(lay, x, 0, x + cd, length, horizontal)
        return c

    # ---------------- 2D 结构 ----------------
    def elbow(self, cd, pitch, n=5, arm=1500, layer=L_POLY):
        """嵌套 L 型转角, 标定 corner rounding 与线宽偏差"""
        c = self.cell("ELBOW_CD%d_P%03d" % (cd, pitch))
        lay = self.layer(layer)
        for i in range(n):
            o = i * pitch  # 每圈向外偏移
            # 竖直臂 + 水平臂拼成 L
            c.shapes(lay).insert(kdb.Box(o, o, o + cd, o + arm))
            c.shapes(lay).insert(kdb.Box(o, o, o + arm, o + cd))
        return c

    def comb(self, cd, pitch, gap, n=10, length=1500, layer=L_POLY):
        """梳齿交错 (interdigitated comb): 上下两条母线各伸出手指互相咬合

        手指端部到对面母线的间距为 gap, 等效于阵列化的头对线结构
        """
        c = self.cell("COMB_CD%d_P%03d_G%03d" % (cd, pitch, gap))
        lay = c.shapes(self.layer(layer))
        bus = 3 * cd
        width_total = (n - 1) * pitch + cd
        height = length + gap  # 母线内侧间距
        lay.insert(kdb.Box(-bus, -bus, width_total + bus, 0))       # 下母线
        lay.insert(kdb.Box(-bus, height, width_total + bus, height + bus))  # 上母线
        for i in range(n):
            x = i * pitch
            if i % 2 == 0:  # 从下母线向上伸
                lay.insert(kdb.Box(x, 0, x + cd, length))
            else:           # 从上母线向下伸
                lay.insert(kdb.Box(x, gap, x + cd, height))
        return c

    def serpentine(self, cd, pitch, n=9, length=1500, layer=L_POLY):
        """蛇形线 (serpentine): 一根连续折线, 桥连/断路电学测试常用"""
        c = self.cell("SERP_CD%d_P%03d" % (cd, pitch))
        lay = c.shapes(self.layer(layer))
        for i in range(n):
            x = i * pitch
            lay.insert(kdb.Box(x, 0, x + cd, length))       # 竖直段
            if i < n - 1:  # 交替在顶部/底部连接相邻竖直段
                y = length - cd if i % 2 == 0 else 0
                lay.insert(kdb.Box(x, y, x + pitch + cd, y + cd))
        return c

    def contact_array(self, size, pitch, nx=8, ny=8, stagger=False,
                      layer=L_CONTACT, name=None):
        """contact/via 方孔阵列, stagger=True 为交错 (半 pitch 错位)"""
        if name is None:
            name = "CT%s_S%d_P%03d" % ("S" if stagger else "", size, pitch)
        c = self.cell(name)
        lay = self.layer(layer)
        for j in range(ny):
            xoff = (pitch // 2) if (stagger and j % 2) else 0
            for i in range(nx):
                x = i * pitch + xoff
                y = j * pitch
                c.shapes(lay).insert(kdb.Box(x, y, x + size, y + size))
        return c

    def bar_via(self, width, aspect, pitch, nx=6, ny=6, layer=L_CONTACT,
                horizontal=False):
        """长条 via (rectangular/bar via), 长宽比 aspect, 区分 V/H 方向"""
        suffix = "H" if horizontal else "V"
        c = self.cell("BAR_W%d_A%d_%s" % (width, aspect, suffix))
        lay = c.shapes(self.layer(layer))
        h = width * aspect
        for j in range(ny):
            for i in range(nx):
                x, y = i * pitch, j * pitch
                self._box(lay, x, y, x + width, y + h, horizontal)
        return c

    # ---------------- SRAM ----------------
    def sram_6t(self, f=F):
        """风格化 6T SRAM 单元 (active / poly / contact 三层)

        尺寸参照 45nm 级 6T 单元 (~0.25 um^2): 宽 24F x 高 10F.
        不追求 DRC 正确, 用于提供有代表性的 2D 图形环境
        """
        c = self.cell("SRAM_6T")
        act, poly, ct = (self.layer(L_ACTIVE), self.layer(L_POLY),
                         self.layer(L_CONTACT))
        W, H = 24 * f, 10 * f

        # active: 两侧 NMOS 宽条 + 中间 PMOS 窄条 (竖直)
        c.shapes(act).insert(kdb.Box(2 * f, 0, 5 * f, H))          # NMOS 左
        c.shapes(act).insert(kdb.Box(19 * f, 0, 22 * f, H))        # NMOS 右
        c.shapes(act).insert(kdb.Box(9 * f, 2 * f, 11 * f, H))     # PMOS 左
        c.shapes(act).insert(kdb.Box(13 * f, 0, 15 * f, 8 * f))    # PMOS 右

        # poly: 两条水平栅 (交叉耦合反相器) + 两个字线栅短条
        c.shapes(poly).insert(kdb.Box(f, 3 * f, 12 * f, 4 * f))    # 栅 1
        c.shapes(poly).insert(kdb.Box(12 * f, 6 * f, 23 * f, 7 * f))  # 栅 2
        c.shapes(poly).insert(kdb.Box(0, 8 * f, 6 * f, 9 * f))     # 传输管 WL 左
        c.shapes(poly).insert(kdb.Box(18 * f, f, 24 * f, 2 * f))   # 传输管 WL 右

        # contact: 源漏与交叉耦合触点
        s = int(1.2 * f)
        for (cx, cy) in [(3 * f, f), (3 * f, 6 * f), (10 * f, 6 * f),
                         (14 * f, 3 * f), (20 * f, 4 * f), (20 * f, 9 * f),
                         (10 * f, 9 * f), (14 * f, 8 * f)]:
            c.shapes(ct).insert(kdb.Box(cx, cy, cx + s, cy + s))
        return c

    def sram_array(self, unit, nx=4, ny=4, f=F):
        """6T 单元镜像阵列 (相邻行/列镜像, 与真实 SRAM 布局一致)

        Trans(rot, mirror, dx, dy): mirror 先沿 x 轴翻转, 再逆时针转 rot*90 度
          rot=2 + mirror  -> 水平翻转 (沿 y 轴镜像)
          rot=0 + mirror  -> 竖直翻转 (沿 x 轴镜像)
          rot=2           -> 旋转 180 (水平+竖直翻转)
        """
        c = self.cell("SRAM_ARRAY_%dx%d" % (nx, ny))
        W, H = 24 * f, 10 * f
        for j in range(ny):
            for i in range(nx):
                mx, my = i % 2, j % 2
                if mx and my:
                    t = kdb.Trans(2, False, (i + 1) * W, (j + 1) * H)
                elif mx:
                    t = kdb.Trans(2, True, (i + 1) * W, j * H)
                elif my:
                    t = kdb.Trans(0, True, i * W, (j + 1) * H)
                else:
                    t = kdb.Trans(0, False, i * W, j * H)
                c.insert(kdb.CellInstArray(unit.cell_index(), t))
        return c

    # ---------------- DRAM ----------------
    def dram_6f2(self, f=40, nx=10, ny=8, angle=18.0):
        """6F^2 埋入式字线 DRAM 阵列 (斜向 active)

        真实 6F^2 布局中 active 岛与字线成一定倾角, 以便每个砖块跨越
        两条字线且接触孔互不干涉. 这里 active 砖块 (长 6F, 宽 1.4F)
        整体倾斜 angle 度, brick-wall 交错排布; 竖直 poly 字线 pitch 2F;
        位线接触 (BL) 在砖块中央, 存储节点接触 (SN) 在砖块两端
        """
        c = self.cell("DRAM_6F2")
        act, poly, ct = (self.layer(L_ACTIVE), self.layer(L_POLY),
                         self.layer(L_CONTACT))
        bl, bw = 6 * f, int(1.4 * f)     # 砖块长/宽
        px, py = 8 * f, 4 * f            # 砖块横向 pitch / 行 pitch
        th = math.radians(angle)
        ux, uy = math.cos(th), math.sin(th)     # 长轴方向
        vx, vy = -math.sin(th), math.cos(th)    # 短轴方向
        hl, hw = bl / 2.0, bw / 2.0
        s = int(1.1 * f)                 # 接触孔边长

        def brick(cx, cy):
            pts = [
                kdb.Point(int(round(cx + sx * hl * ux + sy * hw * vx)),
                          int(round(cy + sx * hl * uy + sy * hw * vy)))
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
            c.shapes(act).insert(kdb.Polygon(pts))
            # 位线接触在中央, 存储节点接触在两端 (沿长轴向内缩)
            for t in (0.0, -(hl - 0.8 * s), hl - 0.8 * s):
                ccx, ccy = cx + t * ux, cy + t * uy
                c.shapes(ct).insert(kdb.Box(int(ccx - s / 2), int(ccy - s / 2),
                                            int(ccx + s / 2), int(ccy + s / 2)))

        for j in range(ny):
            xoff = (px // 2) if j % 2 else 0
            for i in range(nx):
                brick(i * px + xoff + px // 2, j * py + py // 2)

        # 竖直字线覆盖整个阵列
        width_total = nx * px + px // 2
        height_total = ny * py
        for x in range(0, width_total, 2 * f):
            c.shapes(poly).insert(kdb.Box(x, -f, x + f, height_total + f))
        return c

    def hex_contact_array(self, size=60, pitch=130, nx=9, ny=10,
                          layer=L_CONTACT):
        """蜂窝 (六方最密) 接触孔阵列, DRAM 电容排布方式"""
        c = self.cell("DRAM_HEX_S%d_P%03d" % (size, pitch))
        lay = self.layer(layer)
        row_pitch = int(pitch * 0.866)  # sqrt(3)/2
        for j in range(ny):
            xoff = (pitch // 2) if j % 2 else 0
            for i in range(nx):
                x = i * pitch + xoff
                y = j * row_pitch
                c.shapes(lay).insert(kdb.Box(x, y, x + size, y + size))
        return c

    # ---------------- 输出 ----------------
    def write(self, path):
        self._close_row()  # 补上最后一行的 block 框
        self.ly.write(str(path))
        return path


PITCH_SWEEP = (90, 100, 110, 130, 160, 200, 300, 500, 1000)
CD_SWEEP = (40, 45, 50, 60, 70, 80, 100)
GAP_SWEEP = (60, 70, 80, 100, 120, 150)


def build_testkey():
    """构建完整 OPC test key, 返回 TestKey 对象"""
    tk = TestKey()

    # -------- 1D: 两个方向的 pitch sweep --------
    tk.new_row("1D LS pitch sweep V (vertical lines), CD=45nm")
    for pitch in PITCH_SWEEP:
        tk.place(tk.line_space(CD, pitch), "P%d" % pitch)

    tk.new_row("1D LS pitch sweep H (horizontal lines), CD=45nm")
    for pitch in PITCH_SWEEP:
        tk.place(tk.line_space(CD, pitch, horizontal=True), "P%d" % pitch)

    # -------- 1D: 两个方向的 CD linearity --------
    tk.new_row("1D CD linearity V, duty 1:1")
    for cd in CD_SWEEP:
        tk.place(tk.line_space(cd, 2 * cd, name="CD_%d_V" % cd), "CD%d" % cd)

    tk.new_row("1D CD linearity H, duty 1:1")
    for cd in CD_SWEEP:
        tk.place(tk.line_space(cd, 2 * cd, horizontal=True,
                               name="CD_%d_H" % cd), "CD%d" % cd)

    # -------- 1D: 孤立空/沟槽 (反色调) --------
    tk.new_row("Isolated space/trench V+H (inverse tone)")
    for cd in (45, 60, 80, 100):
        tk.place(tk.iso_space(cd), "SP%d V" % cd)
    for cd in (45, 60, 80, 100):
        tk.place(tk.iso_space(cd, horizontal=True), "SP%d H" % cd)

    # -------- 线端: 头对头 (两个方向) --------
    tk.new_row("Tip-to-tip (head-to-head) V, CD=45nm P=130nm")
    for gap in GAP_SWEEP:
        tk.place(tk.tip_to_tip(CD, gap, 130), "G%d" % gap)

    tk.new_row("Tip-to-tip (head-to-head) H, CD=45nm P=130nm")
    for gap in GAP_SWEEP:
        tk.place(tk.tip_to_tip(CD, gap, 130, horizontal=True), "G%d" % gap)

    # -------- 线端: 头对线 (两个方向) --------
    tk.new_row("Tip-to-line V, CD=45nm P=130nm")
    for gap in GAP_SWEEP:
        tk.place(tk.tip_to_line(CD, gap, 130), "G%d" % gap)

    tk.new_row("Tip-to-line H, CD=45nm P=130nm")
    for gap in GAP_SWEEP:
        tk.place(tk.tip_to_line(CD, gap, 130, horizontal=True), "G%d" % gap)

    # -------- 2D: 转角 / 梳齿 / 蛇形 --------
    tk.new_row("2D elbow / corner")
    tk.place(tk.elbow(45, 90), "CD45 P90")
    tk.place(tk.elbow(45, 130), "CD45 P130")
    tk.place(tk.elbow(60, 160), "CD60 P160")

    tk.new_row("2D comb (interdigitated) / serpentine")
    tk.place(tk.comb(45, 130, 70), "comb G70")
    tk.place(tk.comb(45, 130, 100), "comb G100")
    tk.place(tk.serpentine(45, 130), "serp P130")
    tk.place(tk.serpentine(45, 90), "serp P90")

    # -------- Contact / via --------
    tk.new_row("Contact arrays, S=60nm")
    for pitch in (120, 140, 160, 200, 300):
        tk.place(tk.contact_array(60, pitch), "P%d" % pitch)
    tk.place(tk.contact_array(60, 130, stagger=True), "stag P130")
    tk.place(tk.contact_array(60, 1000, nx=2, ny=2, name="CT_ISO"), "iso")

    tk.new_row("Bar via, W=60nm aspect 1:2 / 1:3, V+H")
    for aspect in (2, 3):
        tk.place(tk.bar_via(60, aspect, 200), "A%d V" % aspect)
        tk.place(tk.bar_via(60, aspect, 200, horizontal=True), "A%d H" % aspect)

    # -------- SRAM / DRAM --------
    tk.new_row("SRAM 6T (F=45nm, ~0.25um2)")
    unit = tk.place(tk.sram_6t(), "unit")
    tk.place(tk.sram_array(unit, 4, 4), "4x4 array")

    tk.new_row("DRAM (F=40nm)")
    tk.place(tk.dram_6f2(), "6F2 array")
    tk.place(tk.hex_contact_array(), "hex CT")

    return tk


if __name__ == "__main__":
    from litho.config import PATH

    outdir = os.path.join(str(PATH.repo), "output", "testkey")
    os.makedirs(outdir, exist_ok=True)

    tk = build_testkey()
    oas = tk.write(os.path.join(outdir, "opc_testkey.oas"))
    gds = tk.write(os.path.join(outdir, "opc_testkey.gds"))

    ncells = tk.ly.cells()
    bbox = tk.top.bbox()
    print("生成 %d 个 cell, 版图外框 %.1f x %.1f um" %
          (ncells, bbox.width() / 1000, bbox.height() / 1000))
    print("OASIS:", oas, "(%.1f KB)" % (os.path.getsize(oas) / 1024))
    print("GDS  :", gds, "(%.1f KB)" % (os.path.getsize(gds) / 1024))
