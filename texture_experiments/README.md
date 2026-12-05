# 独立 Texture 实验

总入口 `run_all.py` 顺序执行 RNN、RSNN、SNN surrogate、ANN、GateZO、普通 BDNN 六个独立进程；失败即停止，同一时间只运行一个方法。梯度模型默认单隐藏层49单元、49 epoch、batch size 128、seed 57。Texture-mini 的 Adam 学习率分别为 RNN 0.03、ANN 0.03、RSNN 0.05、SNN surrogate 0.1，betas=(0.9,0.999)、eps=1e-8。默认配置位于 defaults.json，这些学习率覆盖仅作用于 Texture-mini，其他数据集仍使用0.001。GateZO 默认49个增长 loop；普通 BDNN 保留原生参数及停止条件，不受公共 --epochs 限制。两种 BDNN 方法均不使用 Adam。

```bash
python texture_experiments/run_all.py --gpu 0 --epochs 49 --output texture_experiments/outputs_49_tuned
python texture_experiments/run_all.py --experiments rnn rsnn snnsurrogate ann gatezo bdnn
python texture_experiments/run_all.py --cpu --smoke --experiments rnn rsnn snnsurrogate ann gatezo --output /path/to/new-output
python texture_experiments/run_all.py --dry-run
python texture_experiments/bdnn.py --device cpu
sbatch texture_experiments/submit.sbatch --epochs 49 --output texture_experiments/outputs_49_tuned
```

## 数据与模型

默认读取 Texture-mini 的 texture_spikesT450_T77.npz，保留原 train/test 划分、二值脉冲和全部时间步，不重复归一化或编码。输入形状为 (960,77,9)/(240,77,9)，12类 one-hot 标签转整数。Windows 默认目录为 D:/workspace/Avalanche/avalanche-master/dataset/texture-mini，Linux 为 /home/yizhil/pp3/data/texture-mini；可用 --data-root 指定目录或 NPZ 文件。保留 --dataset texture 和 shd 适配，维度由数据适配器提供。

RNN 使用 tanh；ANN 对时间步共享 Linear+ReLU 后求平均。SNN 使用 LIF，beta=0.9、阈值1、减法 reset，reset 梯度 detach，fast-sigmoid surrogate slope=25；RSNN 增加隐藏脉冲递归连接。四个梯度模型保留完整时间反向传播。Python、NumPy、PyTorch 使用统一 seed，禁用 cuDNN benchmark，启用严格确定性算法；不支持确定性实现时明确报错。

GateZO 调用相邻 texture_bdnn_gatezo_bundle，使用既有 validation_checkpoint 协议，nB=1、L_max=49、T_max=20，目标49个实际隐藏单元；候选失败或未达到目标判失败。保留结构搜索所需的训练侧验证，最终测试集不参与结构选择。详细增长规则由现有 growth_policy.py 适配层控制，原 bundle 不修改。

普通 BDNN 将 BDNNversion1-main 的 Python 源码复制到 bdnn_native，直接运行其中的 main_exp1.py → classification()；核心文件和 config.py 与源目录一致，入口只增加数据加载和计量。保留全部原参数，包括 nB=3、L_max=200、T_max=100、tol=0.0005、原 Lambdas/r、alpha=0.13、beta=1。保留原生误差和平台期停止、候选失败处理、逐轮测试、按测试准确率选择并裁剪结构、最终读出重拟合。不会强制达到49单元，不修正原算法中的索引或失败行为。原生 W/U/Beta 及历史数组仍以原文件名保存，文件名中的 20cla/6cla 是遗留命名，不表示当前数据集类别数。

普通 BDNN 原代码使用 CPU 张量及 NumPy，--device 仅指定其 GPU 遥测设备，不会将计算迁移到 GPU。该方法的 GPU 板卡能耗不等于 CPU 训练能耗。独立入口的 --epochs、--batch-size、--seed 仅作兼容，不覆盖原参数或设置随机种子，实际使用全数组计算；总入口不向它传递 --epochs。GateZO 的 --epochs 现在实际控制增长轮数及 nB=1 下的隐藏单元目标，默认49；旧 --max-hidden 若指定必须与 --epochs 相同，候选失败仍记录失败。pp3 根目录总入口保持既有行为，本次修改仅针对 texture_experiments。

RNN 学习率在训练集内固定分层划分768个训练样本和192个验证样本，全部候选使用49轮、batch size 128、相同结构和采样顺序；不读取测试数组。先在种子57–59比较9个学习率，再对原值和最优两个候选补充种子60–61。五种子平均验证准确率：0.001为37.60%，0.02为52.50%，0.03为60.63%，据此固定0.03；各随机种子仍有明显波动。选择记录及逐次结果保存在 rnn_lr_validation.json，脚本为 tune_rnn.py。固定选择后在本地 RTX 4060 Laptop 上用全训练集、seed 57、49轮做对照，0.001与0.03的最终测试准确率分别为20.00%和73.75%，测试结果未用于继续选参。跨设备数值可能不同，不保证集群重复得到同一准确率。

复现 RNN 选参分别运行 `python texture_experiments/tune_rnn.py --output /new/search.json`、`python texture_experiments/tune_rnn.py --lrs 0.005 0.02 0.05 0.1 --output /new/expanded.json` 和 `python texture_experiments/tune_rnn.py --lrs 0.001 0.02 0.03 --seeds 60 61 --output /new/confirm.json`。每条命令的输出路径必须尚不存在；原值与入围值按五个种子的平均验证准确率比较。总入口支持 `--rnn-lr`、`--ann-lr`、`--rsnn-lr`、`--snnsurrogate-lr` 分别覆盖对应模型，独立梯度方法入口可用 `--lr`；最终 config.json 和 checkpoint 均记录实际学习率。

ANN、RSNN、SNN surrogate 使用相同训练侧768/192分层划分和49轮预算，各完成27次验证训练：先以种子57–59比较0.0003、0.001、0.003、0.01、0.03，再补查0.05和0.1；对原值和前两名补充种子60–61，按五种子平均最终验证准确率选择，平局时取较低交叉熵。对应脚本为 tune_learning_rates.py，完整索引、逐次结果、数据与源码哈希记录在 learning_rate_validation.json。脚本不加载 X_test/Y_test，不按最佳验证 epoch 提前截取模型；各候选都使用最后第49轮。

| 方法 | 原学习率五种子平均验证准确率 | 新学习率 | 新学习率五种子平均验证准确率 |
| --- | ---: | ---: | ---: |
| ANN | 53.02% | 0.03 | 97.19% |
| RSNN | 68.85% | 0.05 | 86.98% |
| SNN surrogate | 54.90% | 0.1 | 98.23% |

复现时使用 `python texture_experiments/tune_learning_rates.py --method ann --output /new/ann_search.json`；将 method 替换为 rsnn 或 snnsurrogate。第二阶段追加 `--lrs 0.05 0.1` 并使用新输出文件。确认阶段使用 `--seeds 60 61`，ANN 的 lrs 为 `0.001 0.03 0.1`，RSNN 为 `0.001 0.05 0.03`，SNN surrogate 为 `0.001 0.1 0.05`。以上是验证集选参结果，不等同于测试准确率；固定参数后的同机全训练集对照另外记录在选择文件中，不用于再次调参。

固定选择后的本地 RTX 4060 Laptop、seed 57、49轮完整训练对照：ANN 最终测试准确率从52.92%提高至99.17%，RSNN 从70.42%提高至93.75%，SNN surrogate 从56.25%提高至99.17%；每次仅在最后测试一次，未按测试结果再次选参。各对照的配置除学习率及优化器学习率记录外一致，checkpoint 均核对为49轮并保存实际学习率。这是单种子测试结果，不能替代跨种子测试统计或保证集群设备得到相同数值。

## 指标与测量边界

梯度模型每轮 train_acc 使用训练批次更新前预测的正确数除以样本数，不额外评估训练集。梯度模型及 GateZO 的测试集只在训练结束后评估一次，final_test_acc 仅填入最后一行。GateZO 使用既有增长训练子集准确率，最终行记录重拟合后全训练集准确率。普通 BDNN 保留原生逐轮训练和测试准确率，计量直接接收这些结果，不额外推理；最终行仅记录原生最终测试准确率。普通 BDNN 会使用测试准确率选择结构，因此其测试协议与其他方法不同。

ANN 每10轮、其余梯度模型每5轮形成连续能耗窗口；窗口中不执行报告评估、CSV 写盘或主动日志打印。使用 NVML 累计毫焦耳计数器差值除以1000获得焦耳，按各轮训练耗时分摊。兼容参数 --eval-each-epoch 仅改为单轮能耗窗口，不增加逐轮测试。GateZO 每5个增长尝试形成窗口，最终重拟合另开窗口并追加最后一行。普通 BDNN 按原有 train/test 回调分别计量，保留原生打印，逐轮测试不计入 energy_j，另记 test_energy_j/test_seconds；最终结构选择、读出重拟合和最终测试共用一个原生阶段，标记 final_refit_and_test=1。因此 BDNN 的累计量包含这个最终组合阶段，不能称为纯训练能耗，且不使用五轮窗口。

| 字段 | 定义 |
| --- | --- |
| para_mem_bytes | 模型参数的实际 dtype 字节总和，包含读出；BDNN 每轮记录当前 W/U/Beta，最终行记录裁剪及重拟合后的参数 |
| optimizer_state_bytes | 每轮最后更新后的优化器 state 存储，按底层存储去重，不含 param_groups |
| hiddenstatememfor bp | 每轮各 batch 中 autograd 为 BP 保存的非参数张量底层存储存活峰值，包含保留的输入、标签及中间量 |
| auxiliary_mem_bytes | optimizer_state_bytes 与本轮 BP 保存存储峰值之和，不是同时刻运行时内存峰值 |
| train_cross_entropy | 梯度模型的训练批次交叉熵，按样本数加权 |
| energy_j / power_w | 窗口能量按耗时分摊的逐轮估计 / 逐轮测量时长 |
| total_energy_j / total_power_w | 累计训练能量 / 累计训练测量时长，不对功率求和 |

BDNN/GateZO 无优化器、无 BP，其对应两项及 auxiliary 为0，这不表示运行时无需内存。梯度模型使用 saved_tensors_hooks 记录存储，不克隆或卸载张量；计量本身的开销包含在耗时和能耗中。遥测不可用留空，不回退到功率积分；相等计数器读数保留零差值，短窗口可能小于传感器更新分辨率。

总入口训练开始前约3秒、每0.1秒采样所选 GPU 的板卡功率，只打印一次均值；独立方法启动也测量一次，总入口启动的子进程不重复。该值标记为训练前板卡功率，不保证设备独占空闲，不从训练能耗中扣除。CPU 或接口不可用明确打印原因。

## 保存、跳过与验证

输出目录为 outputs/数据集/full/方法/seed_编号，冒烟使用 smoke 子目录。config.json 保存配置及指标版本，metrics.csv 保存数值指标，model.pt 保存模型；梯度模型还保存 Adam 一阶矩、二阶矩、step 和 completed_epochs。status.json 记录成功或失败；BDNN/GateZO 另存 summary.json 与 final_metrics.json。没有实现中断现场恢复或精确续跑。

普通 BDNN 单独使用 outputs/数据集/full/bdnn/native，配置记录原生超参数、源码哈希及原生测试协议，不复用旧固定49单元的结果。pp3 总入口的 BDNN CSV 增加每轮 para_mem_bytes 和最终 final_para_mem_bytes，保留既有 final_model_bytes（序列化文件大小），二者含义不同。

仅配置相同、status 成功且必要文件非空的实验自动跳过；既有失败、不完整或配置不同的目录拒绝覆盖，需新 --output。Adam 与旧 SGD 配置不匹配。历史 CSV 不改写，不把原始运行显存、checkpoint 文件大小或旧估计量当作本次内存指标。

梯度模型冒烟最多8样本、前16步、1轮；GateZO 每类最多4样本、前16步，仍需达到目标49单元。普通 BDNN 拒绝 --smoke，避免自动截断数据或修改参数；测试使用单独构造的小数据集。test_bdnn.py 检查复制源码一致性、完整 classification 返回数组及随机数状态一致性、入口参数保持原样和结果保存。冒烟不表示完整训练收敛。其他相关回归测试包括 test_startup_power.py、test_energy_blocks.py、test_gatezo_energy_blocks.py、test_bp_memory.py、test_state_memory.py、test_completion.py 和 test_gatezo.py。旧 test_gatezo_metric_parity.py 另外需要本地参考 spec 目录，SHD 测试需要 h5py；缺少这些依赖时不能声称整个测试发现流程通过。
