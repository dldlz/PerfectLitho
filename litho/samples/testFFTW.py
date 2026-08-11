"""FFT 后端速度对比: numpy.fft vs scipy.fft (多线程 pocketfft)

项目已用 scipy.fft 取代 pyfftw: pyfftw 每次构建 FFTW 计划 (默认
FFTW_MEASURE) 都要先做基准测试, 对本项目"每个网格只变换一两次"的
用法反而是纯开销; scipy.fft 无规划开销, 且 workers=-1 时多线程.

运行方式 (在项目根目录):

    python -m litho.samples.testFFTW

注意 fftshift 的用法: 变换前 ifftshift 把零频移到数组原点,
变换后 fftshift 把零频移回中心, 避免频谱出现振荡.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import scipy.fft as sfft

if __name__ == "__main__":
    n = 2048
    a = np.zeros((n, n))
    a[n // 2 - 200 : n // 2 + 200, n // 2 - 200 : n // 2 + 200] = 1.0

    t0 = time.perf_counter()
    ref = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(a)))
    t_np = time.perf_counter() - t0

    t0 = time.perf_counter()
    b = np.fft.fftshift(sfft.fft2(np.fft.ifftshift(a), workers=-1))
    t_sp = time.perf_counter() - t0

    print("%dx%d fft2:  numpy %.1f ms,  scipy(workers=-1) %.1f ms,  加速 %.1fx"
          % (n, n, t_np * 1e3, t_sp * 1e3, t_np / t_sp))
    print("结果最大误差: %.2e" % np.abs(b - ref).max())

    plt.imshow(np.log10(np.abs(b) + 1))
    plt.colorbar()
    plt.title("log10 |FFT| (scipy.fft)")

    from litho.plot import show
    show()
