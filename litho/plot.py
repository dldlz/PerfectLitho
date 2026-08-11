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
    """滚轮缩放: 向上滚放大, 向下滚缩小, 以光标为中心; 双击复位初始视野"""
    home_limits = {ax: (ax.get_xlim(), ax.get_ylim()) for ax in fig.get_axes()}

    def on_scroll(event):
        ax = event.inaxes
        if ax is None or event.xdata is None:
            return
        scale = 1.0 / base_scale if event.button == "up" else base_scale
        x, y = event.xdata, event.ydata
        ax.set_xlim([x + (v - x) * scale for v in ax.get_xlim()])
        ax.set_ylim([y + (v - y) * scale for v in ax.get_ylim()])
        fig.canvas.draw_idle()

    def on_double_click(event):
        ax = event.inaxes
        if ax is None or not event.dblclick or ax not in home_limits:
            return
        xlim, ylim = home_limits[ax]
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("button_press_event", on_double_click)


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


def interactive():
    """给当前所有已创建的图窗安装滚轮缩放、格点读数与数值标注"""
    for num in plt.get_fignums():
        fig = plt.figure(num)
        if getattr(fig, "_litho_interactive", False):
            continue
        fig._litho_interactive = True
        _install_scroll_zoom(fig)
        for ax in fig.get_axes():
            if ax.get_images():
                ax.format_coord = _make_format_coord(ax)
                _install_value_labels(ax)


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
            "[litho.plot] 滚轮缩放, 双击复位, 悬停查看单点数值; "
            "放大到视野内不超过 %d x %d 格点时将显示全部格点数值" % (side, side)
        )
    plt.show()


def plot(ndarray):
    """plots Transversed image, with origin (0,0) at the lower left corner"""
    plt.imshow(ndarray.T, origin="lower")
    show()
