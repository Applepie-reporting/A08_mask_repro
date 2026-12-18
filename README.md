# A08 明场多孔掩膜实验

Windows x64 请完整解压到可写目录，双击 START.cmd。首次联网自动准备 uv、Python 3.11、本地 .venv 和锁定的全部依赖，后续复用。解压路径含中文等非 ASCII 字符时，虚拟环境自动改放在 %LOCALAPPDATA%/A08_mask/py311/.venv，以兼容 CUDA。复现包自动检查 NVIDIA 显卡后运行实验，源码包完成环境准备后提示缺少的输入。支持 CUDA 12 的 NVIDIA 驱动需预先安装。原实验使用 RTX 4060。建议预留 12 GB 以上磁盘空间。仅检查环境可在 PowerShell 运行 `.\START.cmd -SetupOnly`。

## 手动运行（已安装 uv 时可选）

```powershell
uv run --locked python -m pytest -q
uv run --locked --group gpu python run_all.py
```

复现包包含两组 Huygens 导出和参考核，无需启动 Zemax。源码精简包需先从复现包或原项目按相对路径补齐下列文件才能模拟。

- data/zemax/huygens.npz
- data/calibration/radial_psf.npz
- quality_validation/raw_results/psf/zemax/huygens.npz

run_all.py 先生成原 12 场板和网格、四方向刃边测试图，执行 A08 并评价。再生成 0.5 mm 等距板，复用前述测试图，生成对照图和 SVG。结果在 reports/mask_a08 和其 uniform 子目录。重新运行会覆盖同名实验输出。预期等距板检出 3193 孔，11 个留出场平均 MTF 绝对误差约 0.00545，全场网格 PSNR 约 17 dB。

## 仅处理自己的明场图

下列标定只需源码包。输入为 8192² 线性单通道图，先扣暗、平场校正并对齐光轴。原板用 --rings 12，等距板用 --rings 41。

```powershell
uv run --locked python scripts/fit_bright.py bright.tif measured.npz --rings 41 --diameter-px 0.53125
```

以下恢复还需 data/calibration/radial_psf.npz 确定有效像面边界。滤波增益来自 measured.npz。输入图像需要全幅有限值。

```powershell
uv run --locked --group gpu python scripts/restore_tiff.py input.tif measured.npz output.tif --size 8192 --block 256 --halo 16 --batch 32 --gpu
```

公共模块 common.py 和 fps_edge_experiment.py 仅保留本实验调用的函数，移除了对无关基准程序和预生成算子库的依赖。未附原处方、虚拟环境和大型输出 TIFF。SHA256SUMS.txt 列出包内文件校验值。
