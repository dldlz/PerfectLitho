"""Ctrl+C (SIGINT) 立即终止程序.

Python 默认只在字节码之间检查信号: 当程序阻塞在 NumPy/SciPy 的
C/Fortran 代码里 (大矩阵 eigh, FFT, BLAS 乘法等), KeyboardInterrupt
要等 C 调用返回后才会抛出, 长任务按 Ctrl+C 会明显 "卡住".

install() 把 SIGINT 恢复为操作系统默认行为 (SIG_DFL): 按下 Ctrl+C
时内核直接终止进程, 不经过解释器, 因此即使在 C 扩展内部也立即生效.
代价是不打印 KeyboardInterrupt 回溯, 也不执行清理代码 -- 对本项目的
计算脚本来说这正是想要的 "立即停止".

litho/__init__.py 在包导入时自动调用 install(), 所有以
`python -m litho.xxx` 方式运行的程序都自动获得该行为.
"""

import signal
import threading


def install():
    """把 SIGINT 恢复为系统默认处理 (立即杀死进程).

    仅当当前处理器仍是 Python 默认的 KeyboardInterrupt 处理器时才
    替换, 避免覆盖宿主程序自定义的信号处理; 非主线程调用时跳过
    (signal 只能在主线程设置).
    """
    if threading.current_thread() is not threading.main_thread():
        return
    try:
        if signal.getsignal(signal.SIGINT) is signal.default_int_handler:
            signal.signal(signal.SIGINT, signal.SIG_DFL)
    except (ValueError, OSError):  # pragma: no cover - 受限运行环境
        pass
