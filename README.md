# HCFS

SAEV 分层粗细粒度调度的主要实现、训练记录及实验资源。

## 目录

- `hcfs/`：环境、MAPPO学习变体、RCSC、充电控制、传统基线、CCF-Basic、ROS及训练组件。
- `training_records/`：三场景、11种学习方法、三个种子的99组原始训练记录。
- `weights/`：每组对应的第0日初始化权重和第40日最终权重，共198份。
- `data/networks/`：道路网络和能耗校准参数。
- `data/inputs/`：三场景正式×2冻结输入，包含训练和七日测试输入。

输入是经过处理的需求、OD、车辆初态和能耗随机流，并非纽约TLC原始记录。训练记录和权重按场景、方法、种子分类。

## 获取大文件

权重和冻结输入使用Git LFS管理。克隆仓库时需安装Git LFS并执行：

```bash
git lfs install
git lfs pull
```

## HCFS训练示例

在项目根目录、MASAV环境下执行。启动检查只加载资源和模型，不推进环境或更新模型：

```bash
python -B -u -m hcfs.training --scene siouxfalls --seed 41002 --check
```

开启40个Episode的HCFS训练：

```bash
python -B -u -m hcfs.training --scene siouxfalls --seed 41002 --episodes 40 \
  --output "./runs/hcfs_siouxfalls_41002_$(date +%Y%m%d_%H%M%S)"
```

终端每120个调度step打印进度，每个Episode结束保存权重。新运行结果写入独立的 `runs/` 目录，已有目录不会被覆盖。该入口专用于HCFS；其余方法的实现和原始训练记录保留在对应模块和目录中。

源码经过功能重组。SiouxFalls/41002入口已通过零环境步启动检查；尚未完成整个40日训练或与论文冻结版本的端到端数值等价验证。原始训练记录及已训练权重保持不变，不代表由重组代码重新生成。
