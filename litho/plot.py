"""绘图交互辅助

interactive(): 给当前所有图窗安装三种交互能力
  1. 滚轮缩放 -- 以光标位置为中心放大/缩小
  2. 悬停读数 -- 光标移到 imshow 图像上时, 窗口状态栏显示
     坐标、格点行列号和该格点的数值
  3. 格点数值标注 -- 放大到视野内格点数不超过 MAX_LABEL_CELLS 时,
     每个格子中央自动显示数值, 缩小后自动隐藏

show(): interactive() + plt.show(), 项目内各演示统一用它收尾
"""

import matplotlib.pyplot as plt
import numpy as np

# 视野内格点数低于该值时显示全部数值标签 (过大将导致界面卡顿)
MAX_LABEL_CELLS = 1600


def _make_format_coord(ax):
    """为含图像的坐标轴生成显示格点数值的 format_coord"""
    images = ax.get_images()

    def format_coord(x, y):
        text = "x=%.6g, y=%.6g" % (x, y)
        for im in images:
            arr = im.get_array()
            if arr is None:
                continue
            left, right, bottom, top = im.get_extent()
            ny, nx = arr.shape[:2]
            fx = (x - left) / (right - left)
            if im.origin == "upper":
                fy = (y - top) / (bottom - top)
            else:
                fy = (y - bottom) / (top - bottom)
            if not (0 <= fx < 1 and 0 <= fy < 1):
                continue
            col = min(int(fx * nx), nx - 1)
            row = min(int(fy * ny), ny - 1)
            val = arr[row, col]
            if np.ma.is_masked(val):
                text += " | [%d,%d] masked" % (row, col)
            else:
                text += " | [%d,%d] = %.6g" % (row, col, val)
            break
        return text

    return format_coord


def _install_scroll_zoom(fig, base_scale=1.4):
    """缩放/复位交互, 返回连接 id 列表 (便于重绘前断开旧回调)

    - 滚轮: 以光标为中心放大/缩小
    - 键盘 + / = 放大, - 缩小 (光标在图内以光标为中心, 否则以视野中心)
    - 双击 或 键盘 0: 复位初始视野
    - 工具栏 Home 按钮同样可复位 (安装时把初始视野压入导航栈)
    """
    home_limits = {
        ax: (ax.get_xlim(), ax.get_ylim())
        for ax in fig.get_axes()
        # 排除 colorbar (matplotlib 内部给 colorbar 轴设置 '<colorbar>' 标签)
        # 与其他非导航轴
        if ax.get_navigate() and ax.get_label() != "<colorbar>"
    }

    def apply_zoom(ax, x, y, scale):
        ax.set_xlim([x + (v - x) * scale for v in ax.get_xlim()])
        ax.set_ylim([y + (v - y) * scale for v in ax.get_ylim()])

    def reset(ax):
        xlim, ylim = home_limits[ax]
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    def on_scroll(event):
        ax = event.inaxes
        if ax is None or event.xdata is None or ax not in home_limits:
            return
        scale = 1.0 / base_scale if event.button == "up" else base_scale
        apply_zoom(ax, event.xdata, event.ydata, scale)
        fig.canvas.draw_idle()

    def on_double_click(event):
        ax = event.inaxes
        if ax is None or not event.dblclick or ax not in home_limits:
            return
        reset(ax)
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key in ("+", "=", "-"):
            scale = 1.0 / base_scale if event.key in ("+", "=") else base_scale
            if event.inaxes is not None and event.inaxes in home_limits:
                targets = [event.inaxes]
            else:
                targets = list(home_limits)
            for ax in targets:
                if event.inaxes is ax and event.xdata is not None:
                    x, y = event.xdata, event.ydata
                else:
                    x = 0.5 * sum(ax.get_xlim())
                    y = 0.5 * sum(ax.get_ylim())
                apply_zoom(ax, x, y, scale)
            fig.canvas.draw_idle()
        elif event.key == "0":
            for ax in home_limits:
                reset(ax)
            fig.canvas.draw_idle()

    # 把初始视野压入工具栏导航栈, 让 Home 按钮对滚轮缩放也生效
    toolbar = getattr(fig.canvas, "toolbar", None)
    if toolbar is not None and hasattr(toolbar, "push_current"):
        toolbar.push_current()

    return [
        fig.canvas.mpl_connect("scroll_event", on_scroll),
        fig.canvas.mpl_connect("button_press_event", on_double_click),
        fig.canvas.mpl_connect("key_press_event", on_key),
    ]


def _install_value_labels(ax):
    """放大后在每个格子中央显示数值, 缩小后自动隐藏"""
    im = ax.get_images()[0]
    arr = im.get_array()
    if arr is None or arr.ndim != 2:
        return
    left, right, bottom, top = im.get_extent()
    ny, nx = arr.shape
    dx = (right - left) / nx
    dy = (top - bottom) / ny
    cmap, norm = im.get_cmap(), im.norm
    texts = []

    def cell_center(row, col):
        cx = left + (col + 0.5) * dx
        if im.origin == "upper":
            cy = top + (row + 0.5) * (bottom - top) / ny
        else:
            cy = bottom + (row + 0.5) * dy
        return cx, cy

    def update(_ax=None):
        for t in texts:
            t.remove()
        texts.clear()

        xlo, xhi = sorted(ax.get_xlim())
        ylo, yhi = sorted(ax.get_ylim())
        c0 = max(int(np.floor((xlo - left) / dx)), 0)
        c1 = min(int(np.ceil((xhi - left) / dx)), nx)
        if im.origin == "upper":
            r0 = max(int(np.floor((top - yhi) / abs(dy))), 0)
            r1 = min(int(np.ceil((top - ylo) / abs(dy))), ny)
        else:
            r0 = max(int(np.floor((ylo - bottom) / dy)), 0)
            r1 = min(int(np.ceil((yhi - bottom) / dy)), ny)
        n_cells = max(c1 - c0, 0) * max(r1 - r0, 0)
        if n_cells == 0 or n_cells > MAX_LABEL_CELLS:
            return

        fontsize = 9 if n_cells <= 400 else 7
        for row in range(r0, r1):
            for col in range(c0, c1):
                val = arr[row, col]
                if np.ma.is_masked(val):
                    continue
                # 按格子底色亮度自动选黑/白文字保证可读
                r, g, b, _ = cmap(norm(val))
                color = "black" if (0.299 * r + 0.587 * g + 0.114 * b) > 0.5 else "white"
                cx, cy = cell_center(row, col)
                texts.append(
                    ax.text(cx, cy, "%.3g" % val, ha="center", va="center",
                            fontsize=fontsize, color=color, clip_on=True)
                )

    ax.callbacks.connect("xlim_changed", update)
    ax.callbacks.connect("ylim_changed", update)
    update()


def make_figure_interactive(fig):
    """(重新)给单个图窗安装滚轮缩放、格点读数与数值标注

    可在 fig.clf() 重绘后再次调用: 会先断开上一次安装的回调,
    避免滚轮事件重复叠加
    """
    for cid in getattr(fig, "_litho_cids", []):
        fig.canvas.mpl_disconnect(cid)
    fig._litho_cids = _install_scroll_zoom(fig)
    fig._litho_interactive = True
    for ax in fig.get_axes():
        if ax.get_images():
            ax.format_coord = _make_format_coord(ax)
            _install_value_labels(ax)


def interactive():
    """给当前所有已创建的图窗安装滚轮缩放、格点读数与数值标注"""
    for num in plt.get_fignums():
        fig = plt.figure(num)
        if getattr(fig, "_litho_interactive", False):
            continue
        make_figure_interactive(fig)


def show():
    """interactive() + plt.show()"""
    interactive()
    has_image = any(
        ax.get_images() for num in plt.get_fignums()
        for ax in plt.figure(num).get_axes()
    )
    if has_image:
        side = int(np.sqrt(MAX_LABEL_CELLS))
        print(
            "[litho.plot] 滚轮或 +/- 键缩放, 双击或 0 键复位 (工具栏 Home 也可), "
            "悬停查看单点数值; "
            "放大到视野内不超过 %d x %d 格点时将显示全部格点数值" % (side, side)
        )
    plt.show()


def plot(ndarray):
    """plots Transversed image, with origin (0,0) at the lower left corner"""
    plt.imshow(ndarray.T, origin="lower")
    show()
