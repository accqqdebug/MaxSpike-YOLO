# MaxSpike-YOLO · Gen1 完整模型

The complete Gen1 event detector is documented below. For the MS COCO RGB implementation, training and evaluation, see [COCO README](coco/README.md).

入口固定为 Gen1、T=5、MDS-ResNet34 和 0124 解耦头。目录包含网络实现、训练损失、数据集与配对加载器、训练和评测入口、配置，以及两份运行必需的小权重。训练和评测使用同一套检测器。

## 1. 环境

在 Linux x86-64、NVIDIA GPU 上运行。原机使用 Python 3.12.3、PyTorch 2.8.0+cu128、torchvision 0.23.0、PyTorch Lightning 2.3.3、SpikingJelly 0.0.0.0.14 和 CuPy 13.6。需能使用 CUDA 12.x 和 NVRTC。

```bash
cd MaxSpike-YOLO
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch,cupy; print(torch.__version__, torch.cuda.get_device_name(), cupy.cuda.runtime.getDeviceCount())"
```

下面所有正式运行命令均从本目录执行。

## 2. 准备 Gen1

**复现现有实验最快的方式是复用同一批已处理 ZIP。** 七份 ZIP 放在同一目录，无须解压。程序按记录编号随机读取，并自动从包内索引生成 Lightning 数据集使用的本地索引。

| 文件 | 用途 | 样本数 |
|---|---|---:|
| `train.zip` | 100 ms 常规训练窗口 | 72,146 |
| `pair100.zip`、`pair200.zip` | 相同训练目标及时间戳的短、长窗口 | 每份 3,066 |
| `val100.zip`、`val200.zip` | 完整验证集两个窗口长度 | 每份 20,329 |
| `test100.zip`、`test200.zip` | 官方测试集两个窗口长度 | 每份 30,605 |

请把上述文件放入 `$GEN1_ARCHIVES`，或者按下文从原始事件构建。

**从原始事件重建。** 使用 Gen1 原始官方划分，每个划分直接包含同名的 `*_bbox.npy` 与 `*_td.dat.h5` 或 `*_td.dat`。HDF5 文件需要 `events/{t,x,y,p}`。输入必须保留事件时间戳、极性和原始标注。仅有预聚合事件图像时无法恢复相同时间窗。

```bash
python -m pip install h5py hdf5plugin   # 读取 HDF5 格式时安装
export GEN1_ARCHIVES="$PWD/gen1_archives"
for split in train val test; do
  python src/prepare_archives.py --raw /path/to/raw_gen1 --split "$split" --output "$GEN1_ARCHIVES"
done
```

训练配对采用原筛选种子 277，以训练集时间戳分层抽样，优先覆盖有行人的窗口，并在 200 ms 窗口有效后保留对应 100 ms 样本。官方验证和测试按标注时间对齐两个窗口，短窗无事件时保留空事件及其标注。每个窗口均编码成 T=5、4 通道、240×304。每个时间步使用两个微时间箱和两种极性。原始数据重建脚本会在输出前核对样本数；本次运行验证使用的是本地原有 ZIP，未从头重建全部七份。

## 3. 正式训练和断点恢复

```bash
export GEN1_ARCHIVES=/absolute/path/to/gen1_archives
export RUN_DIR="$PWD/run_gen1"
bash run.sh train
```

训练使用种子 445、单 GPU、混合精度、batch size 4、梯度累积 8 次、梯度裁剪 1.0 和 AdamW。主训练集按原代码做几何增强，稀疏的双窗配对样本提供额外监督。初始学习率为 0.001，5 轮 warm-up，调度参数为 100 轮。每轮跑验证损失。启用早停时训练器使用 `max_epochs=-1`，监控 `val_loss`，`min_delta=0.0005`、`patience=12`。

首次启动会加载随包的 `weights.pt`，用于初始化 0124 的四组参数，包括冻结的基础候选框分支；主干采用正式实验的初始化方式。`screening/axis_weights/band_train.pt` 是最终框修正读出的固定小权重。这两个文件均随包提供。训练中的检测器整机权重由 Lightning 单独保存。

再次执行相同命令，程序自动从 `$RUN_DIR/aug-ckpt-od-gen1-mdsresnet-34-train/last.ckpt` 恢复模型、优化器和轮次。独立重跑请指定一个新的 `RUN_DIR`。训练保留验证损失最低的五个断点，满足早停后将选中的路径写入 `$RUN_DIR/best_for_test.txt`。

## 4. 完整评测

```bash
bash run.sh test       # 官方测试集，30,605 个窗口
bash run.sh val        # 单独需要验证集 AP 时运行，20,329 个窗口
```

默认读取上述最佳权重。评测已有完整模型权重时可以直接指定绝对路径：

```bash
CHECKPOINT=/absolute/path/to/model.ckpt bash run.sh test
```

将选定的模型权重保存为 `gen1_full_best.ckpt` 后运行下列命令。

```bash
  CHECKPOINT="$PWD/gen1_full_best.ckpt" bash run.sh test
```

评测 batch size 为 1。输出包括 AP、AP50、AP75、按面积分组的 AP/AR，以及 `test: Total sparsity: 非零数 / 总数 (百分比)`。这里百分比是监测脉冲位置的 **FR**。AP 输出以 0–1 表示，论文百分数需乘 100。Lightning 的指标名沿用 `val_AP_...`；真正的划分由 `run.sh test` 或 `val` 决定。终端记录可用 `bash run.sh test 2>&1 | tee official_test.log` 保存。

## 5. 完整模型的代码路径

| 计算环节 | 文件 | 在正式模型中的作用 |
|---|---|---|
| 样本和批次 | `src/data/datasets/gen1_od_dataset.py`、`gen1_hdf5_loader.py`、`dual_gen1.py` | 将稀疏事件还原为脉冲输入，按索引对齐 100/200 ms 窗口，检查标注一致性并组合常规和配对样本 |
| 脉冲主干与 PLIF | `src/models/MDS_ResNet.py`、`detection_backbone.py`、`event_plif.py` | MDS-ResNet34 提取多尺度时序特征；主干使用可学习膜时间常数，配置指定的金字塔读出还使用事件条件神经元 |
| 高频特征和 5D-PANet | `src/models/max_spikeformer.py`、`detection_neck.py`、`pan_path.py` | HighFrequencyMSF 在 S4 上处理空间和时间细节，通过 S4→S3 顶向下传递和自底向上融合连接五个时空特征层 |
| 多视图与 0124 解耦头 | `src/models/view_attention.py`、`detection_head.py`、`task_features.py`、`rank_geometry.py` | SSD 分类与回归分支产生初始预测；跨视图结果映射回原始坐标后，0124 使用事件与候选框特征调整排序、质量和几何 |
| KCL | `src/motion_noise_loss.py`、`shiba_kcl.py` | 在配对训练窗口中结合冻结教师与事件运动线索，对候选框分支施加运动一致性监督 |
| FCBR 和最终读出 | `src/full25_spectrum.py`、`pyramid_fcbr.py`、`screened_axis.py`、`spectral_readout.py`、`view_consensus.py` | 训练用 `rank_coherent` 频谱与排序损失；推理使用固定 `band_train` 参数，根据双窗、多视图证据对框做有界修正 |
| 联合训练与评测 | `src/object_detection_module.py`、`object_detection.py` | 组装检测器、加载初始化、计算联合损失、更新参数、选择断点，并输出 AP 和 FR |

模型的实际配置保存在 `settings.json`、`src/dynamic_config.json`、`src/dynamic_mode.txt`、`src/models/pan_config.json` 和 `src/models/fusion_config.json`。主损失是分类与回归损失；有配对样本时增加多视图关系、候选框和运动一致性项。FCBR 训练项的最大系数为 0.012，随前 6 个全局更新步递增。精确的条件分支和权重以 `DetectionLitModule.step` 为准。

## 6. 交付时的验证

从原始 HDF5 重建了验证录制 `17-03-30_12-42-34_500000_60500000` 的 66 个时间戳。100 ms、200 ms 各生成 66 个窗口，逐一与原正式缓存比对，事件坐标、事件特征、目标框和类别均相等。

在独立目录中，实际用原训练 ZIP 和随包的小权重运行了 9 个训练批次、2 个验证批次，完成反向传播、优化器更新和断点保存。随后用独立包严格加载正式训练的 epoch 11 检测器权重，走 `run.sh val` 的评测路径，完成 4 个验证窗口的检测、AP 汇总和 FR 统计。这些运行验证入口和权重兼容性；正式结果应采用所选权重在完整划分上的输出。完整数据、运行中的优化器状态和最终检测器断点单独存放，不随源码目录分发。原实现的许可证见 `src/LICENSE`，第三方代码保留文件内版权说明。
